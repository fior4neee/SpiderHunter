"""Rule-based checks for the plan the agent submits before it writes the answer.

A plan is a dict:
  tables          ["dataset.table", ...]
  join_keys       ["a.user_id = b.user_id", ...]            (empty for a single table)
  filters         [{"column": "t.country_name", "value": "United States of America"}, ...]
  output_columns  ["date", "growth_rate", ...]
  grain           "one row per date"

Checks: required parts are present, tables and columns exist in the task's schema, and
string filter values were seen in the data the agent has looked at. With an unknown
schema the existence checks are skipped.
"""
import re
from typing import Any, Dict, List, Tuple

PLAN_FIELDS = ("tables", "join_keys", "filters", "output_columns", "grain")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_NUMBER_OR_DATE_RE = re.compile(r"^[\d\s.,:/\-+%]+$")
# Columns every BigQuery table has without declaring them
_PSEUDO_COLUMNS = {"_table_suffix", "_partitiontime", "_partitiondate", "_file_name"}
_SHARD_SUFFIX_RE = re.compile(r"(_?\d{4,8}|_?\*)$")


def _table_family(ref: str) -> str:
    """Table name without a date / wildcard suffix: events_20201101 and events_* are one
    family (shards of the same table are unioned, not joined)."""
    name = str(ref).strip().strip("`").split(".")[-1].lower()
    return _SHARD_SUFFIX_RE.sub("", name) or name


def _segments(ref: str) -> List[str]:
    """Identifier parts of a reference such as `proj.dataset.table_*` or t.event_params.key."""
    return [s.lower() for s in _IDENT_RE.findall(str(ref).replace("`", " "))]


def _table_known(ref: str, tables: set) -> bool:
    segs = _segments(ref)
    if not segs:
        return False
    name = re.sub(r"_?\*$", "", str(ref).strip().strip("`").split(".")[-1]).lower()
    if name in tables or segs[-1] in tables:
        return True
    # wildcard / date-suffixed tables: ga_sessions_* and ga_sessions_20170802 match
    # ga_sessions_20170801 (schema files often list only some shards)
    if name and any(t.startswith(name) for t in tables):
        return True
    family = _table_family(ref)
    return bool(family) and any(_table_family(t) == family for t in tables)


def _column_known(ref: str, columns: set) -> bool:
    # a.b.c is accepted when any part is a column (alias.column, column.nested_field)
    return any(s in columns or s in _PSEUDO_COLUMNS for s in _segments(ref))


def validate_plan(plan: Any, schema: Dict[str, List[str]], seen_text: str = "") -> Tuple[bool, List[str]]:
    """Returns (accepted, problems)."""
    problems: List[str] = []
    if not isinstance(plan, dict):
        return False, ["The plan must be a dict with the keys: " + ", ".join(PLAN_FIELDS) + "."]

    tables = plan.get("tables") or []
    join_keys = plan.get("join_keys") or []
    filters = plan.get("filters") or []
    output_columns = plan.get("output_columns") or []
    grain = plan.get("grain")

    if not isinstance(tables, list) or not tables:
        problems.append("`tables` must list at least one table.")
        tables = []
    if not isinstance(output_columns, list) or not output_columns:
        problems.append("`output_columns` must list the columns of the answer.")
    if not isinstance(grain, str) or not grain.strip():
        problems.append("`grain` must say what one row of the answer is (e.g. 'one row per user per month').")
    if not isinstance(join_keys, list):
        problems.append("`join_keys` must be a list (empty if there is a single table).")
        join_keys = []
    if not isinstance(filters, list):
        problems.append("`filters` must be a list (empty if nothing is filtered).")
        filters = []
    if len({_table_family(t) for t in tables}) > 1 and not join_keys:
        problems.append("Several tables are listed but `join_keys` is empty: say how they are joined.")

    known_tables = {t.lower() for t in schema.get("tables", [])}
    known_columns = {c.lower() for c in schema.get("columns", [])}

    if known_tables:
        for t in tables:
            if not _table_known(t, known_tables):
                problems.append(f"Table `{t}` was not found in this database.")
    if known_columns:
        for jk in join_keys:
            for side in str(jk).split("="):
                if side.strip() and not _column_known(side, known_columns):
                    problems.append(f"Join key `{side.strip()}` does not name a column of this database.")

    for f in filters:
        if not isinstance(f, dict) or "column" not in f:
            problems.append(f"Filter {f!r} must be a dict with `column` and `value`.")
            continue
        if known_columns and not _column_known(f["column"], known_columns):
            problems.append(f"Filter column `{f['column']}` does not name a column of this database.")
        values = f.get("value")
        for v in (values if isinstance(values, list) else [values]):
            if isinstance(v, str) and len(v.strip()) >= 2 and not _NUMBER_OR_DATE_RE.match(v.strip()):
                if v.strip() not in seen_text:
                    problems.append(
                        f"Filter value '{v}' for `{f['column']}` has not appeared in any query result "
                        f"so far: check the real values in the data first (spelling, case, format).")
    return (not problems), problems


def format_plan(plan: Dict[str, Any]) -> str:
    lines = []
    for key in PLAN_FIELDS:
        lines.append(f"- {key}: {plan.get(key)}")
    return "\n".join(lines)
