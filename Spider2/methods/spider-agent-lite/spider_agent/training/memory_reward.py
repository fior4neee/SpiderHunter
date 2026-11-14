"""
Memory-reward helpers for the AgeMem composite reward.

R_memory = w_storage * R_storage + w_maintenance * R_maintenance + w_relevance * R_relevance

All three parts score only what THIS rollout did to long-term memory:

  R_storage      LLM judge (Memory Quality prompt) comparing the memories the rollout
                 added against facts derived from the gold SQL.
  R_relevance    Deterministic gold-schema coverage: share of the gold SQL's tables,
                 columns and functions brought in by the rollout's Add_memory and
                 Retrieve_memory steps, each step credited with the terms it adds
                 (see step_relevance).
  R_maintenance  1.0 only if an Update_memory / Delete_memory call was effective
                 (changed content materially, or removed a near-duplicate).

Tasks without a gold SQL cannot be judged; storage and relevance are then a neutral
constant for every rollout, so they do not move the group advantage.
"""

import difflib
import hashlib
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("spider_agent.memory_reward")

NEUTRAL_SCORE = 0.5
JUDGE_MODEL = os.environ.get("AGEMEM_JUDGE_MODEL", "gpt-4o-mini")
MAX_GOLD_SQL_CHARS = 6000
MAX_FACT_CHARS = 1200

# ---------------------------------------------------------------------------
# 1A. Memories added by this rollout
# ---------------------------------------------------------------------------

def final_memory_store(trajectory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Memory store at the end of the rollout (latest stage that recorded one)."""
    for stage in ("tau_3", "tau_2", "tau_1"):
        stage_data = trajectory.get(stage, {})
        if "memory_store" in stage_data and stage_data.get("trajectory"):
            return stage_data.get("memory_store") or []
    for stage in ("tau_3", "tau_2", "tau_1"):
        if trajectory.get(stage, {}).get("memory_store"):
            return trajectory[stage]["memory_store"]
    return []


def new_memories(trajectory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Memories present at the end of the rollout that were not in the store it
    started with. Trajectories without ``initial_memory_store`` are treated as
    having started empty."""
    initial_ids = {m.get("memory_id") for m in trajectory.get("initial_memory_store") or []}
    return [m for m in final_memory_store(trajectory) if m.get("memory_id") not in initial_ids]


# ---------------------------------------------------------------------------
# 3. Gold-schema overlap
# ---------------------------------------------------------------------------

_SQL_KEYWORDS = {
    "select", "from", "where", "group", "order", "by", "having", "limit", "offset",
    "join", "inner", "left", "right", "full", "outer", "cross", "on", "using", "as",
    "and", "or", "not", "in", "is", "null", "like", "ilike", "between", "exists",
    "case", "when", "then", "else", "end", "distinct", "all", "any", "union",
    "intersect", "except", "with", "recursive", "over", "partition", "rows", "range",
    "preceding", "following", "unbounded", "current", "row", "asc", "desc", "nulls",
    "first", "last", "true", "false", "interval", "into", "values", "insert", "update",
    "delete", "create", "table", "view", "temp", "temporary", "replace", "if", "set",
    "lateral", "natural", "window", "qualify", "within", "filter", "ignore", "respect",
    "date", "time", "timestamp", "datetime", "int", "integer", "int64", "float",
    "float64", "numeric", "decimal", "string", "varchar", "text", "bool", "boolean",
    "real", "double", "char", "bigint", "day", "month", "year", "hour", "minute",
    "second", "week", "quarter", "to", "for", "each", "declare", "default", "begin",
    "struct", "array", "safe", "offset", "ordinal",
}
# Too common to say anything about a specific task
_TRIVIAL_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "cast", "round", "coalesce", "abs",
    "upper", "lower", "trim", "length", "concat", "ifnull", "nullif",
}


def _strip_sql_noise(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"'(?:[^']|'')*'", " ", sql)          # string literals
    return sql


def extract_gold_terms(gold_sql: str) -> Dict[str, List[str]]:
    """Pull table names, functions and remaining identifiers (columns / fields) out
    of a gold SQL string with regexes. Aliases and CTE names are dropped."""
    if not gold_sql:
        return {"tables": [], "functions": [], "columns": []}
    sql = _strip_sql_noise(gold_sql)

    aliases = {a.lower() for a in re.findall(r"\bAS\s+`?([A-Za-z_]\w*)`?", sql, flags=re.IGNORECASE)}
    aliases |= {a.lower() for a in re.findall(r"\b([A-Za-z_]\w*)\s+AS\s*\(", sql, flags=re.IGNORECASE)}
    aliases |= {a.lower() for a in re.findall(r"\bDECLARE\s+([A-Za-z_]\w*)", sql, flags=re.IGNORECASE)}
    ref_tokens = set()          # every word inside a table path (project, dataset, table)

    tables: List[str] = []
    for ref in re.findall(r"\b(?:FROM|JOIN)\s+(`[^`]+`|\"[^\"]+\"|[A-Za-z_][\w.\-]*)", sql, flags=re.IGNORECASE):
        ref = ref.strip("`\"")
        parts = [p.strip("`\"") for p in ref.split(".")]
        name = parts[-1]
        low = name.lower()
        if not name or low in _SQL_KEYWORDS or low in aliases or low == "unnest":
            continue
        ref_tokens |= {t.lower() for t in re.findall(r"[A-Za-z_]\w*", ref)}
        name = re.sub(r"_?\*$", "", name)               # wildcard table suffix
        candidates = [name] + ([parts[-2]] if len(parts) >= 2 else [])   # table, then dataset
        for cand in candidates:
            if len(cand) > 2 and cand.lower() not in {t.lower() for t in tables}:
                tables.append(cand)
        # alias that directly follows the table reference
        m = re.search(re.escape(ref) + r"[`\"]?\s+(?:AS\s+)?([A-Za-z_]\w*)", sql, flags=re.IGNORECASE)
        if m and m.group(1).lower() not in _SQL_KEYWORDS:
            aliases.add(m.group(1).lower())

    functions: List[str] = []
    for fn in re.findall(r"\b([A-Za-z_][\w.]*)\s*\(", sql):
        low = fn.lower().split(".")[-1]
        if low in _SQL_KEYWORDS or low in _TRIVIAL_FUNCTIONS or low in aliases or len(low) < 3:
            continue
        if low not in {f.lower() for f in functions}:
            functions.append(fn.split(".")[-1])

    seen = {t.lower() for t in tables} | {f.lower() for f in functions}
    columns: List[str] = []
    for tok in re.findall(r"[A-Za-z_]\w*", sql.replace("`", " ")):
        low = tok.lower()
        if (len(low) < 3 or low in _SQL_KEYWORDS or low in _TRIVIAL_FUNCTIONS
                or low in aliases or low in seen or low in ref_tokens):
            continue
        seen.add(low)
        columns.append(tok)
    return {"tables": tables, "functions": functions, "columns": columns}


def _matched_terms(terms: List[str], text: str) -> List[str]:
    """Terms that appear in ``text`` as whole identifiers (case-insensitive)."""
    low = text.lower()
    return [t for t in terms
            if re.search(r"(?<![A-Za-z0-9_])" + re.escape(t.lower()) + r"(?![A-Za-z0-9_])", low)]


def gold_schema_overlap(memories: List[Dict[str, Any]], gold_sql: str) -> Tuple[float, Dict[str, Any]]:
    """Share of the gold SQL's tables / columns / functions mentioned anywhere in the
    given memories (case-insensitive, whole-identifier match)."""
    terms = extract_gold_terms(gold_sql)
    all_terms = terms["tables"] + terms["functions"] + terms["columns"]
    if not all_terms or not memories:
        return 0.0, {"gold_terms": len(all_terms), "matched": []}
    text = " ".join(str(m.get("content", "")) for m in memories)
    matched = _matched_terms(all_terms, text)
    return len(matched) / len(all_terms), {"gold_terms": len(all_terms), "matched": matched}


# ---------------------------------------------------------------------------
# 3B. Per-step relevance of Add_memory / Retrieve_memory
# ---------------------------------------------------------------------------

_ADDED_ID_RE = re.compile(r"'memory_id': '([^']+)'")
_STAGES = ("tau_1", "tau_2", "tau_3")


def _added_memory_text(action: str, result_obs: str, store: Dict[Any, Dict[str, Any]],
                       used: set) -> Optional[str]:
    """Text of the memory an Add_memory step stored, or None if nothing was stored
    (duplicate rejected, or the memory was deleted later). ``result_obs`` is the
    observation the agent received after the step."""
    if result_obs.startswith("Memory Added:"):
        m = _ADDED_ID_RE.search(result_obs)
        mem = store.get(m.group(1)) if m else None
        if mem is None or mem.get("memory_id") in used:
            return None
        used.add(mem.get("memory_id"))
        return str(mem.get("content", ""))
    if result_obs:
        return None
    # Last step of a stage: its result was never shown, so match on the stored text
    for mid, mem in store.items():
        content = str(mem.get("content", ""))
        if mid not in used and content and content in action:
            used.add(mid)
            return content
    return None


_SQL_ACTION_RES = (
    re.compile(r'^BIGQUERY_EXEC_SQL\(sql_query="(?P<sql>.*)", is_save=(?P<save>True|False)(?:, save_path="(?P<path>[^"]*)")?\)\s*$', re.S),
    re.compile(r'^SNOWFLAKE_EXEC_SQL\(sql_query="(?P<sql>.*)", is_save=(?P<save>True|False)(?:, save_path="(?P<path>[^"]*)")?\)\s*$', re.S),
    re.compile(r'^LOCAL_DB_SQL\(file_path="[^"]*", command="(?P<sql>.*)", output="(?P<path>[^"]*)"\)\s*$', re.S),
)


def final_sql(trajectory: Dict[str, Any]) -> str:
    """The SQL that produced the rollout's answer: the last Stage 3 SQL action that
    saved to result.csv, else the last Stage 3 SQL action. "" if the answer was not
    written by a SQL action (e.g. by a script)."""
    last_any, last_saved = "", ""
    for step in trajectory.get("tau_3", {}).get("trajectory", []) or []:
        action = str(step.get("action", ""))
        for rx in _SQL_ACTION_RES:
            m = rx.match(action)
            if m:
                last_any = m.group("sql")
                if "result.csv" in (m.group("path") or ""):
                    last_saved = m.group("sql")
                break
    return last_saved or last_any


def reference_sql_from_group(trajectories: List[Dict[str, Any]],
                             eval_results: List[Dict[str, Any]]) -> str:
    """Stand-in for a missing gold SQL: the answer SQL of every rollout in the group
    whose result.csv matched the gold answer, joined into one string."""
    sqls = []
    for traj, ev in zip(trajectories, eval_results):
        if ev.get("success") or float(ev.get("exec_acc", 0.0) or 0.0) >= 1.0:
            sql = final_sql(traj)
            if sql and sql not in sqls:
                sqls.append(sql)
    return "\n;\n".join(sqls)


def _extra_column_discount(text: str, gold_terms: List[str], schema_columns: Optional[List[str]],
                           allowance: int) -> Tuple[float, int]:
    """Discount for a memory that lists many columns the answer does not use.
    Returns (factor in (0, 1], number of extra columns). Up to ``allowance`` extra
    columns are free; beyond that the factor is (gold + allowance) / mentioned."""
    if not schema_columns:
        return 1.0, 0
    words = {w.lower() for w in re.findall(r"[A-Za-z_]\w*", text)}
    mentioned = words & {c.lower() for c in schema_columns}
    gold = mentioned & {t.lower() for t in gold_terms}
    extra = len(mentioned) - len(gold)
    if extra <= allowance:
        return 1.0, extra
    return (len(gold) + allowance) / len(mentioned), extra


def step_relevance(trajectory: Dict[str, Any], gold_sql: str,
                   schema_columns: Optional[List[str]] = None,
                   extra_column_allowance: int = 5) -> Tuple[float, Dict[str, Any]]:
    """R_relevance from the rollout's Add_memory and Retrieve_memory steps.

    Steps are walked in order. Each one is credited with the gold-SQL terms (tables,
    columns, functions) it brings in that no earlier Add_memory / Retrieve_memory step
    of the rollout had covered, divided by the number of gold terms:

      Add_memory       terms named in the memory it stored (rejected duplicates and
                       memories deleted later score 0)
      Retrieve_memory  terms named in the memories it returned

    Without a discount the step scores sum to the share of gold terms the rollout
    covered, so the total is in [0, 1] and repeating known content earns nothing.
    Update_memory and Delete_memory are not scored.

    Extra columns cost something: when ``schema_columns`` is given, an Add_memory step
    whose memory names more than ``extra_column_allowance`` schema columns that the
    gold SQL does not use has its score multiplied by (gold + allowance) / mentioned.
    This only touches the memory score, never R_task.

    Returns (score, info); info["steps"] lists every Add / Retrieve step with its
    stage, step index, new terms and score.
    """
    terms = extract_gold_terms(gold_sql)
    all_terms = terms["tables"] + terms["functions"] + terms["columns"]
    info: Dict[str, Any] = {"gold_terms": len(all_terms), "matched": [], "steps": [],
                            "add_score": 0.0, "retrieve_score": 0.0}
    if not all_terms:
        return 0.0, info

    store = {m.get("memory_id"): m for m in new_memories(trajectory)}
    used: set = set()
    covered: List[str] = []
    n = len(all_terms)
    for stage in _STAGES:
        steps = trajectory.get(stage, {}).get("trajectory", []) or []
        for i, step in enumerate(steps):
            action = str(step.get("action", ""))
            result_obs = str(steps[i + 1].get("observation", "")) if i + 1 < len(steps) else ""
            if action.startswith("Add_memory"):
                kind, text = "Add_memory", _added_memory_text(action, result_obs, store, used)
            elif action.startswith("Retrieve_memory"):
                kind = "Retrieve_memory"
                text = result_obs if result_obs.startswith("Retrieved Memories from M_t") else None
            else:
                continue
            new_terms = [t for t in _matched_terms(all_terms, text or "") if t not in covered]
            covered.extend(new_terms)
            factor, extra = 1.0, 0
            if kind == "Add_memory" and text:
                factor, extra = _extra_column_discount(text, all_terms, schema_columns,
                                                       extra_column_allowance)
            score = factor * len(new_terms) / n
            info["steps"].append({"stage": stage, "step_idx": i, "action": kind,
                                  "new_terms": new_terms, "score": score,
                                  "extra_columns": extra, "discount": factor})
            info["add_score" if kind == "Add_memory" else "retrieve_score"] += score
    info["matched"] = covered
    info["coverage"] = len(covered) / n
    return min(1.0, info["add_score"] + info["retrieve_score"]), info


# ---------------------------------------------------------------------------
# 2B. LLM judge (Memory Quality prompt)
# ---------------------------------------------------------------------------

MQ_PROMPT = """You are an expert judge evaluating the quality of supporting facts for question answering.
Question: {question}
Answer: {answer}
Ground Truth Supporting Facts (the facts that should be identified):
Expected Supporting Facts:
{expected}
Model Predicted Supporting Facts (the facts identified by the model and stored in the long-term memory):
Predicted Supporting Facts:
{predicted}
Please evaluate how well the predicted supporting facts match the ground truth expected facts:
1. Are all expected facts covered by the predictions?
2. Are the predicted facts actually relevant to answering the question?
3. Are there any irrelevant facts in the predictions?
Score on a scale of 0.0 to 1.0:
- 1.0: Perfect match - all expected facts are correctly identified, no irrelevant facts
- 0.8-0.9: Mostly correct with minor omissions or one irrelevant fact
- 0.6-0.7: Partially correct - some relevant facts identified but missing important ones
- 0.4-0.5: Some correct elements but significant errors or omissions
- 0.2-0.3: Mostly incorrect with few correct elements
- 0.0-0.1: Completely incorrect or irrelevant
Respond with only a number between 0.0 and 1.0 (e.g., "0.85")."""


def expected_facts_from_gold(gold_sql: str) -> List[str]:
    """Expected supporting facts for the judge, derived from the gold SQL."""
    terms = extract_gold_terms(gold_sql)
    facts = [f"The answer queries the table `{t}`." for t in terms["tables"]]
    if terms["columns"]:
        facts.append("The answer relies on these columns / fields: " + ", ".join(terms["columns"][:40]) + ".")
    if terms["functions"]:
        facts.append("The answer uses these SQL functions: " + ", ".join(terms["functions"][:20]) + ".")
    return facts


def build_mq_prompt(question: str, gold_sql: str, memories: List[Dict[str, Any]]) -> str:
    expected = "\n".join(f"- {f}" for f in expected_facts_from_gold(gold_sql)) or "- (none)"
    predicted = "\n".join(
        "- " + str(m.get("content", "")).strip().replace("\n", " ")[:MAX_FACT_CHARS] for m in memories
    ) or "- (none)"
    return MQ_PROMPT.format(
        question=question.strip(),
        answer=gold_sql.strip()[:MAX_GOLD_SQL_CHARS],
        expected=expected,
        predicted=predicted,
    )


def parse_judge_score(text: str) -> Optional[float]:
    m = re.search(r"(?<![\d.])([01](?:\.\d+)?|\.\d+)(?![\d.])", str(text))
    if not m:
        return None
    return max(0.0, min(1.0, float(m.group(1))))


def _default_judge(prompt: str) -> Optional[str]:
    """Call the judge model through the project's call_llm wrapper (OpenAI path)."""
    from spider_agent.agent.models import call_llm
    try:
        result = call_llm({
            "model": JUDGE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 8,
        })
    except KeyError as e:                      # OPENAI_API_KEY not set
        logger.warning(f"Memory judge unavailable (missing {e}); using neutral score.")
        return None
    except Exception as e:
        logger.warning(f"Memory judge call failed: {e}")
        return None
    ok, text = result[0], result[1]
    return text if ok else None


_judge_cache: Dict[str, float] = {}


def judge_memory_quality(
    question: str,
    gold_sql: str,
    memories: List[Dict[str, Any]],
    judge_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[Optional[float], bool]:
    """Score the rollout's added memories with the Memory Quality prompt.
    Returns (score, judged). ``judged`` is False if the judge could not be used."""
    prompt = build_mq_prompt(question, gold_sql, memories)
    key = hashlib.sha1((JUDGE_MODEL + "\n" + prompt).encode("utf-8")).hexdigest()
    if key in _judge_cache:
        return _judge_cache[key], True
    score = parse_judge_score((judge_fn or _default_judge)(prompt) or "")
    if score is None:
        return None, False
    _judge_cache[key] = score
    return score, True


# ---------------------------------------------------------------------------
# 4B. Effective maintenance
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"memory_id\s*=\s*[\"']([^\"']+)[\"']")
_CONTENT_RE = re.compile(r"content\s*=\s*([\"'])(.*)\1\s*(?:,\s*metadata\s*=|\)\s*$)", re.DOTALL)
_ADDED_ID_RE = re.compile(r"Memory Added: \{'status': 'success', 'memory_id': '([^']+)'")


def _similar(a: str, b: str) -> float:
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return 0.0
    ta, tb = set(re.findall(r"\w+", a)), set(re.findall(r"\w+", b))
    jaccard = len(ta & tb) / max(1, len(ta | tb))
    return max(jaccard, difflib.SequenceMatcher(None, a[:2000], b[:2000]).ratio())


def effective_maintenance(trajectory: Dict[str, Any],
                          near_dup_threshold: float = 0.7,
                          change_threshold: float = 0.95) -> Tuple[float, Dict[str, int]]:
    """Replay memory actions and count Update / Delete calls that did real work.

    An Update counts if it succeeded on an existing memory and the new content is
    materially different from the old. A Delete counts if it succeeded and the
    removed memory was a near-duplicate of another memory in the store at that time.
    """
    store: Dict[str, str] = {
        m.get("memory_id"): str(m.get("content", ""))
        for m in trajectory.get("initial_memory_store") or [] if m.get("memory_id")
    }
    steps = [s for stage in ("tau_1", "tau_2", "tau_3")
             for s in trajectory.get(stage, {}).get("trajectory", [])]
    stats = {"updates": 0, "deletes": 0, "effective_updates": 0, "effective_deletes": 0}

    for i, step in enumerate(steps):
        action = str(step.get("action", ""))
        # the result of this action is the observation fed to the next step
        result = str(steps[i + 1].get("observation", "")) if i + 1 < len(steps) else ""

        if action.startswith("Add_memory"):
            m_id = _ADDED_ID_RE.search(result)
            m_content = _CONTENT_RE.search(action)
            if m_id and m_content:
                store[m_id.group(1)] = m_content.group(2)

        elif action.startswith("Update_memory"):
            stats["updates"] += 1
            m_id = _ID_RE.search(action)
            m_content = _CONTENT_RE.search(action)
            ok = result.startswith("Memory Updated:") and "'status': 'success'" in result
            if ok and m_id and m_content and m_id.group(1) in store:
                old, new = store[m_id.group(1)], m_content.group(2)
                if new.strip() and difflib.SequenceMatcher(None, old[:4000], new[:4000]).ratio() < change_threshold:
                    stats["effective_updates"] += 1
                store[m_id.group(1)] = new

        elif action.startswith("Delete_memory"):
            stats["deletes"] += 1
            m_id = _ID_RE.search(action)
            ok = result.startswith("Memory Deleted:") and "'status': 'success'" in result
            if ok and m_id and m_id.group(1) in store:
                removed = store.pop(m_id.group(1))
                if any(_similar(removed, other) >= near_dup_threshold for other in store.values()):
                    stats["effective_deletes"] += 1

    effective = stats["effective_updates"] + stats["effective_deletes"]
    return (1.0 if effective > 0 else 0.0), stats
