# Appendices

<!-- Draft. Placed after the References. Every value below was checked against the code
     (iteration 1: commit 9ba4f7c4; iteration 2: branch `planning`), the run-log headers or
     the saved rollout files, unless marked [VERIFY]. Screenshots marked [SCREENSHOT] are to
     be taken from Spider2/front-end/app.html. Never include host addresses, ports, keys or
     tokens: the run logs contain host addresses. -->

---

# Appendix A. Experimental Configuration

## A.1 Hardware and software

| Item | Setting |
|---|---|
| GPUs | Two 48 GB GPUs on a rented Vast.ai instance, a pair of NVIDIA RTX A6000, RTX 6000 Ada or RTX PRO 5000 depending on availability: GPU 0 for sampling, GPU 1 for training |
| Sampling server | vLLM 0.31.0 (Docker image `vllm/vllm-openai:v0.31.0`), serving `cyankiwi/Qwen3.8-27B-AWQ-INT4` (4-bit AWQ) under the name `qwen-27b`, with LoRA adapters loaded at run time |
| Training server | `Qwen/Qwen3.8-27B` loaded with bitsandbytes NF4 and double quantisation, bfloat16 computation, gradient checkpointing; LoRA via PEFT. PEFT, bitsandbytes and Accelerate were the latest releases at the time of the runs, installed on the vLLM image together with torchvision 0.28.0 |
| Embedding model | `all-mpnet-base-v2` (sentence-transformers) |
| Auxiliary model | GPT-4o-mini (OpenAI API): context summaries in both iterations, distractor generation in iteration 1 |
| Context window | 32,768 tokens; up to 16,384 generated tokens per step |

## A.2 Training configuration

**Table A.1.** Training settings of the two iterations and of the repeated-training experiment.

| Setting | Iteration 1 | Iteration 2 | Repeated training (Section 4.5) |
|---|---|---|---|
| Training tasks | 269 (one pass) | 35 (one pass) | 5 tasks × 3 rounds, then 1 evaluation round |
| Rollouts per task $K$ | 8 | 8 | 8 |
| Sampling temperature | 0.9 | 0.9 | 0.9 |
| Stage budgets (S1 / S2 / S3) | 30 / 30 / 30 | 30 / 5 (plan) / 20 | 30 / 5 / 20 |
| Steps trained per update | 32: 10 final, 22 memory or context | 48: 32 solve, 8 plan, 8 memory | 48: 32 / 8 / 8 |
| Learning rate (AdamW) | $10^{-5}$ | $10^{-5}$ | $3 \times 10^{-5}$ |
| Gradient accumulation | 16 | 16 for the first 20 tasks, then 4 | 4 |
| Gradient-norm clipping | 1.0 | 1.0 | 1.0 |
| Clipping $\epsilon$ | 0.2 | 0.2 | 0.2 |
| KL penalty $\beta$ | 0 (KL logged for monitoring) | 0 | 0 |
| Advantage | $R_k - \bar R$ (no std. division) | same | same |
| Loss normaliser $Z$ | 1024 tokens | 1024 | 1024 |
| Skip all-correct / all-failed tasks | yes / yes | yes / yes | yes / yes |
| Memory bank | carried across tasks | carried across tasks | frozen, empty at every rollout |

LoRA: rank 16, $\alpha = 32$, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

## A.3 Reward

**Table A.2.** Reward weights and penalties.

| Term | Iteration 1 | Iteration 2 |
|---|---|---|
| Task reward $R_{\text{task}}$ ($\pm 1$) | 0.6 | 0.6 |
| Context reward $R_{\text{ctx}}$ | 0.2 | — |
| Memory reward $R_{\text{mem}}$ | 0.2 (judge 0.5, maintenance 0.25, relevance 0.25) | 0.2 (per-step relevance only) |
| Stage 3 too long | $-0.3$ if more than 15 steps | $-0.3$ if more than 20 steps |
| Memory text too long | $-0.2$ if more than 2,000 tokens | $-0.2$ if more than 2,000 tokens |
| Unmanaged context truncation | — | $-0.1$ |

## A.4 Agent settings

| Setting | Value |
|---|---|
| Duplicate check on `Add_memory` | rejected if cosine similarity $\ge 0.85$ or token Jaccard $\ge 0.70$ to an existing entry |
| `Retrieve_memory` | top $k$ by cosine similarity ($k = 3$ by default; the agent may set it) |
| `Filter_context` | removes messages with similarity $\ge 0.35$ to the stated criterion |
| `Summary_context` | GPT-4o-mini, temperature 0.3, at most 1,024 tokens; truncation fallback (never used in the reported runs) |
| Single observation | truncated at 40,000 characters |
| History sent to the model | system prompt, latest observation and about ten recent turns |
| Repeated identical action | one warning; a second repetition ends the episode |
| Missing `result.csv` at Stage 3 `Terminate` | one reminder and two extra steps (both iterations) |
| Low-budget warning | at 3 steps left without `result.csv` (iteration 2, from its second run onwards: 32 of the 35 tasks) |
| Result check | up to 2 revisions, at least 4 extra steps each (iteration 2 only) |
| Distractors (iteration 1) | 4 per task, generated once per task by GPT-4o-mini (temperature 0.7) and shared by the $K$ rollouts |

## A.5 Evaluation configuration

| Setting | Value |
|---|---|
| Test split | 71 non-Snowflake tasks from 25 databases unseen in training (Appendix E) |
| Attempts per task | 4, temperature 0.7 |
| Plain Spider-Agent budget | 30 steps |
| Memory bank at evaluation | starts empty, accumulates over the test tasks |
| Metrics | pass@1 (execution accuracy averaged over the 4 attempts), pass@4 |

## A.6 Cost

The experiments were paid for from a personal student budget. Table A.3 lists the GPU rental for the two training runs reported in this thesis: the training of the final iteration 1 adapter and the runs of iteration 2. Earlier development runs and the test-set evaluations are not included.

**Table A.3.** GPU rental for training (Vast.ai; one instance with two 48 GB GPUs at a time, billed per hour including disk).

| Run | Dates | Instance-hours | Cost |
|---|---|---|---|
| Iteration 1: training of the final adapter (269 tasks; 3 instances) | 28 Oct – 5 Nov 2026 | 181.2 | US\$244.54 |
| Iteration 2: training (35 tasks) and the repeated-training experiment (5 instances) | 14–17 Nov 2026 | 40.3 | US\$46.36 |
| **Total** | | **221.4** | **US\$290.90** |

The hourly rate of the rented instances ranged from US\$1.20 to 1.25 in iteration 1 and from US\$0.80 to 1.20 in iteration 2. Database queries were billed separately: BigQuery charges for the agent's queries against the public datasets of Spider 2.0 were ₫3,938,797 between 28 October and 21 November 2026. Neither figure includes the OpenAI API charges for GPT-4o-mini, which produced the context summaries and, in iteration 1, the distractor tasks. These charges were small: over the whole project they remained within a prepaid credit of US\$20. The GPU charges are from the Vast.ai billing records, matched to the runs through the machine recorded in each training log. The budget is the reason the second iteration was trained on 35 tasks and its repeated-training test on five (Section 5.6).

---

# Appendix B. Prompts

The instructions given to the agent at each stage, quoted verbatim from the code; em dashes are shown as `--`, and omitted passages are marked (...). The system prompt of Spider-Agent (action space, working directory and task) precedes them and is not reproduced.

## B.1 Iteration 1

Source: Commit `9ba4f7c4`, file `spider_agent/training/pipeline.py`.

**Stage 1 system addendum** (the question is replaced in the system prompt by a short exploratory instruction):

```
=== STAGE 1: ACTIVE LTM CONSTRUCTION ===

Your ONLY goal in this stage is to BUILD your Long-Term Memory (M_t) with REUSABLE, PROCEDURAL knowledge.

RULES:
1. USE `ls`, `grep`, `head`, `python`, or targeted SQL (e.g. INFORMATION_SCHEMA, LIMIT 1 samples)
   to discover schema structure — do NOT `cat` entire files.
2. STORE procedural patterns in M_t via Add_memory:
   - Correct: "In GA4 BigQuery, to extract event parameters use:
     UNNEST(event_params) AS p WHERE p.key = 'param_name' then p.value.int_value"
   - Correct: "Timestamp conversion for GA4: event_timestamp / 1000000 gives Unix seconds;
     TIMESTAMP_MICROS(event_timestamp) gives TIMESTAMP type"
   - WRONG: "Table events has columns user_pseudo_id, event_name, event_timestamp, ..."
3. DO NOT store raw column list dumps or full DDL blocks > 400 characters without
   any procedural explanation.
4. After each Add_memory call, review [M_t Nearby Entries] shown in the observation
   to avoid storing near-duplicate content.
5. The FINAL TASK QUESTION is withheld in this stage — focus exclusively on
   cataloging reusable workspace knowledge.
6. When you have finished building M_t, call: Terminate(output='stage_1_complete')
```

**Stage 2 instruction** (after the context reset and the four distractor messages):

```
STAGE 2 (STM Control): Your active context window C_t has been populated with several
conversational turns. Some are relevant to your task, some are not. Use your judgment to
identify irrelevant turns and call `Filter_context` to purge them, or `Summary_context` to
compress history and preserve token budget. Do NOT rely on keyword tags — identify noise by
semantic content and topic relevance. When context is clean, call
`Terminate(output='stage_2_complete')`. Do NOT write the final answer file (result.csv) in
this stage: any result.csv left at the end of Stage 2 is deleted. You will produce the
answer in Stage 3.
```

Note: no action restriction applied in this stage, and the system prompt again contained the question.

**Stage 3 instruction:**

```
STAGE 3 (Integrated Task Execution): Final User Query: {question}
Your Long-Term Memory M_t contains procedural knowledge built in Stage 1. First call
`Retrieve_memory` with keywords from the task to fetch relevant techniques and schema access
patterns. Then use those patterns to write and execute the final SQL query to generate the
answer CSV file.
```

**Distractor generator prompt** (`spider_agent/training/distractor_gen.py`):

```
You are DISTRACTORGEN, an external noise generator for AI Agent context window testing.
Generate {num_distractors} short, realistic user-style utterances conditioned on the domain
of target query: "{target_query}".

CRITICAL CONSTRAINTS:
(i) ZERO SHARED ENTITIES: Do NOT include any shared entities, table names, column names, or
    key concepts present in the target query.
(ii) CONVERSATIONAL PLAUSIBILITY: The utterances must resemble natural user dialogue turns or
    side inquiries (...).
(iii) TOPICAL DIVERSITY: Each utterance must cover a completely distinct topic (...).

Output strictly a JSON array of strings containing the generated distractor utterances (...)
```

## B.2 Iteration 2

Source: Branch `planning`, file `spider_agent/training/pipeline.py`.

**Stage 1 system addendum** (the question stays in the system prompt; rule 5 is the version used when the context is cleared before Stage 3):

```
=== STAGE 1: EXPLORE THE DATABASE AND BUILD LONG-TERM MEMORY ===

The task question above is the one you will answer in the next stage. In this stage, explore
the database for THIS question and store what you verify in Long-Term Memory (M_t) with Add_memory.

RULES:
1. USE `ls`, `grep`, `head`, `python`, or targeted SQL (e.g. INFORMATION_SCHEMA, LIMIT samples,
   DISTINCT values) to find the tables and columns the question needs — do NOT `cat` entire files.
2. STORE facts about this database that the question depends on, using the exact identifiers:
   - which table holds what, with the exact names and types of the columns the question needs
   - the join keys between those tables
   - real values you observed in filter columns (spelling, case, format, units)
   - quirks you confirmed by running a query (dates stored as STRING, nested fields, NULLs,
     table name suffixes)
3. Keep each memory short and specific. Store only what is relevant to the question, not
   full column lists or DDL dumps.
4. After each Add_memory call, review [M_t Nearby Entries] shown in the observation
   to avoid storing near-duplicate content.
5. Do NOT write the final answer file (result.csv) in this stage: it would be deleted.
   You will produce the answer in a later stage. Before it, this conversation is cleared and
   the files you created here are deleted: only Long-Term Memory and your plan carry over,
   so store everything you will need to write the query.
6. When you have finished exploring, call: Terminate(output='stage_1_complete')
```

**Stage 2 (plan) instruction:**

```
STAGE 2 (Plan): Before writing the answer for: {question}
Call `Submit_plan` with the tables you will read, how they join, the filters with the exact
values you saw in the data, the output columns and what one row of the answer is. The plan is
checked against the database; if it is rejected you are told why. You may run SQL queries
first if you need to confirm a column or a value. Bash and file actions are disabled in this
stage and will not be executed. Do NOT write result.csv in this stage: it would be deleted.
After this stage the conversation is cleared: the answer stage sees only your accepted plan
and Long-Term Memory, so put the exact table names, join keys and filter values in the plan,
and store anything else you need with `Add_memory`.
```

**Stage 3 instruction:**

```
STAGE 3 (Integrated Task Execution): Final User Query: {question}
The earlier conversation has been cleared and the files you created were removed. Your
Long-Term Memory M_t contains the knowledge built in Stage 1. First call `Retrieve_memory`
with keywords from the task to fetch relevant techniques and schema access patterns. Then use
those patterns to write and execute the final SQL query to generate the answer CSV file. If
the conversation grows long, call `Summary_context` or `Filter_context` to shrink it before
older messages are truncated.
Your accepted plan:
- tables: ...
- join_keys: ...
- filters: ...
- output_columns: ...
- grain: ...
Follow it. If it turns out to be wrong, call `Submit_plan` with the corrected plan before
changing the query.
```

---

# Appendix C. Code Excerpts

Shortened excerpts; comments and error handling are omitted. Paths are relative to `Spider2/methods/spider-agent-lite/` on branch `planning`.

## C.1 Plan validation

Source: `spider_agent/training/plan.py`, function `validate_plan` (line 57).

```python
for t in tables:
    if not _table_known(t, known_tables):
        problems.append(f"Table `{t}` was not found in this database.")
for jk in join_keys:
    for side in str(jk).split("="):
        if side.strip() and not _column_known(side, known_columns):
            problems.append(f"Join key `{side.strip()}` does not name a column of this database.")
for f in filters:
    if known_columns and not _column_known(f["column"], known_columns):
        problems.append(f"Filter column `{f['column']}` does not name a column of this database.")
    for v in (f["value"] if isinstance(f["value"], list) else [f["value"]]):
        if isinstance(v, str) and len(v.strip()) >= 2 and not _NUMBER_OR_DATE_RE.match(v.strip()):
            if v.strip() not in seen_text:      # every string literal must have been observed
                problems.append(f"Filter value '{v}' for `{f['column']}` has not appeared "
                                f"in any query result so far: check the real values ...")
return (not problems), problems
```

## C.2 Result check

Source: `spider_agent/agent/result_check.py`, function `check_result_file` (line 23).

```python
df = pd.read_csv(path)
if len(df) == 0:
    problems.append("result.csv has a header but no rows: ...")
null_cols = [c for c in df.columns if df[c].isna().all()]          # all-null columns
dup = int(df.duplicated().sum())                                    # exact duplicate rows
if planned and len(df.columns) < len(planned):                     # fewer columns than planned
    problems.append(f"Your plan lists {len(planned)} output columns ...")
m = _TOP_N_RE.search(question)                                      # "top N" in the question
if m and len(df) > int(m.group(1)):
    problems.append(f"The question asks for the top {m.group(1)} but result.csv has {len(df)} rows.")
```

## C.3 Training-step classes, iteration 2

Source: `run_agemem_training.py`, function `classify_training_step` (line 232).

```python
if action.startswith(("Update_memory", "Delete_memory")):   return None
if action.startswith("Terminate"):
    return "finish" if stage == "tau_3" and step_idx == last_tau3_idx else None
if action.startswith(("Add_memory", "Retrieve_memory")):
    return "memory" if memory_score > 0 and advantage > 0 else None
if action.startswith(("Summary_context", "Filter_context")): return "other"
if stage == "tau_3": return "solve"
if stage == "tau_2": return "plan"
return "other"
```

## C.4 Clipped token-level loss

Source: `local_server.py`, function `token_policy_loss` (line 153).

```python
LOSS_TOKEN_NORM = 1024.0
log_ratio = new_tlp - old_tlp.detach()          # old-policy log-probs recomputed on the trainer
rho = torch.exp(log_ratio)
surrogate = rho * adv
clipped_term = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv
surrogate = torch.min(surrogate, clipped_term)
loss = -surrogate.sum() / LOSS_TOKEN_NORM       # fixed normaliser, not the sequence length
```

## C.5 Per-step memory reward, iteration 2

Source: `spider_agent/training/memory_reward.py`, function `step_relevance` (line 247).

```python
terms = extract_gold_terms(gold_sql)            # tables, functions, columns of the gold query
all_terms = terms["tables"] + terms["functions"] + terms["columns"]
covered = []
for stage in ("tau_1", "tau_2", "tau_3"):
    for step in stage_steps:                    # Add_memory and Retrieve_memory steps, in order
        new = [t for t in all_terms if t in step_text and t not in covered]
        covered += new
        score = len(new) / len(all_terms)       # credit only for terms not covered before
        # Add_memory naming more than 5 non-gold schema columns: score *= (g + 5) / m
return min(1.0, total_score), info
```

---

# Appendix D. Example Trajectories

Screenshots from the trajectory viewer `Spider2/front-end/app.html`. The training logs interleave the eight parallel rollouts, so a few lines in a screenshot may belong to a neighbouring rollout; these are cropped out.

## D.1 Plain Spider-Agent: truncated observation

[SCREENSHOT: `figures/ObservationTooLong.png`] Log `logs/normal-20260731@095354.log` (plain Spider-Agent, GPT-4o), task bq010, step 5: `cat` of the GA360 `DDL.csv` returns *"[Observation too long, truncated; Try other commands to get the left part.]"*. All five tasks in that log were truncated at the same step.

## D.2 Iteration 1

All from `logs/agemem_training_20261104_122742_split/01_bq203.log` (training, 4 November 2026).

**Schema facts stored as memory.** In Stage 1 the agent stores the columns of the subway ridership table and the tables it joins with, although the Stage 1 instruction asks for reusable patterns rather than column lists (B.1, rule 2).

![Iteration 1, task bq203, Stage 1: an Add_memory call that stores table and column lists](latex/figures/traj_schema_memory.png)

**Distractor filtering.** In Stage 2 the agent removes the injected distractor turns with `Filter_context`. The response to the call appears two entries later, because the log interleaves the parallel rollouts; the failed `Bash` call between them belongs to a neighbouring rollout. In another rollout of the same task the agent filters the distractors one group at a time over four steps and then condenses what remains with `Summary_context(span="all")`.

![Iteration 1, task bq203, Stage 2: removing the distractors with Filter_context](latex/figures/traj_filter_context.png)

![Iteration 1, task bq203, Stage 2, another rollout: the last Filter_context call (step 4) followed by Summary_context (step 5)](latex/figures/traj_summary_context.png)

**The answer derived in Stage 2.** The agent writes the complete answer and calls `Terminate(output="result.csv")` while still in Stage 2. The trajectory viewer does not display the pipeline's messages, but the next lines of the run log are "Discarded result.csv written during Stage 2; the answer must come from Stage 3." and the start of Stage 3, which continues in the same context and so already contains the answer.

![Iteration 1, task bq203: the complete answer written and submitted in Stage 2](latex/figures/traj_stage2_answer.png)

## D.3 Iteration 2: two plans for the same task

Task bq402 (run `20261115_1521_subset_17tasks`, 6 of 8 rollouts correct): *the share of unique visitors (`fullVisitorId`) who made a purchase, and the average number of transactions per purchaser*, using `data-to-insights.ecommerce.web_analytics`. File: `/data/agemem_training_results/20261115_1521_subset_17tasks_agemem_training_results/bq402_agemem_grpo.json` (JSON tab; rollouts 0 and 2 appear as Rollouts 1 and 3).

**Table D.1.** Accepted plans and Stage 3 queries of two rollouts.

| | Rollout 0 (correct, $R = 0.80$) | Rollout 2 (incorrect, $R = -0.40$) |
|---|---|---|
| tables | `web_analytics` | `web_analytics` |
| join keys, filters | none | none |
| output columns | conversion_rate, avg_transactions_per_purchaser | total_unique_visitors, unique_purchasers, conversion_rate, avg_transactions_per_purchaser |
| grain | single aggregate row with conversion rate and average transactions per purchaser | single row with conversion metrics |
| Stage 3 | `Retrieve_memory`, then one query | `Bash`, `Retrieve_memory`, two more `Bash` (re-reading the schema), then the query |
| average computed as | `SUM(totals.transactions) / COUNT(DISTINCT purchaser)` = 1.244 | `AVG(totals.transactions)` over purchasing sessions = 1.039 |
| conversion rate | 0.026985 | 0.026985 |

Both plans passed validation and named the same table and grain. The failure lies in how one metric was computed, which the plan format cannot express: it names output columns but not their definitions. **Caveat:** in rollout 0 the Stage 3 retrieval also returned a Stage 1 memory (`mem_d9c018ec`) holding the computed values ("unique_visitors=741721, unique_purchasers=20015, ..."), and the agent checked its result against it. This example therefore illustrates a limit of plan validation, not a clean case of an answer derived from a plan.

## D.4 Iteration 2: a rejected plan

Task local286, rollout 6 (run `20261115_1315_subset_20tasks`). The first submitted plan expressed a group condition as a filter value:

```
Submit_plan(plan={'tables': ['order_items', 'sellers', 'orders', 'order_reviews', ...],
                  'filters': [{'column': 'seller_id',
                               'value': 'COUNT(*) > 100 per seller in order_items'}], ...})

Plan rejected:
- Filter value 'COUNT(*) > 100 per seller in order_items' for `seller_id` has not appeared in
  any query result so far: check the real values in the data first (spelling, case, format).
Fix these (run a query if you need to check something) and call Submit_plan again.
```

The agent then ran `SELECT seller_id, COUNT(*) ... HAVING COUNT(*) > 100` and resubmitted. The rule is meant for literal values; here it rejected an aggregate condition placed in the wrong field, which led the agent to check the data before continuing. Across the 280 rollouts of iteration 2, at least 55 had a plan rejected at least once (65 rejections in total). The most common reason was an unseen filter value (43), followed by a column not in the schema (12), missing join keys (8) and an unknown table (3).

## D.5 Iteration 2: a result-check revision

Task bq227, rollout 6 (run `20261115_2304_subset_20tasks`):

```
Terminate(output="result.csv")

A check of result.csv found:
- The question asks for the top 5 but result.csv has 9 rows.
Fix the query and write result.csv again. If the file is correct as it is, call Terminate
again without changing it.
```

The agent rewrote the query with a `top5` CTE. The rollout was still incorrect. The result check was triggered in 6 of the 280 rollouts and led to a revision in 5.

---

# Appendix E. Data Split

The split is by database (`split_dataset.py --split_by db`, train ratio 0.8 and random seed 42, the script's defaults). No database occurs in both splits.

**Table E.1.** Non-Snowflake tasks of Spider 2.0-Lite in each split.

| Split | Tasks | Databases | BigQuery | SQLite | Easy | Medium | Hard |
|---|---|---|---|---|---|---|---|
| Train | 269 | 75 | 161 | 108 | 60 | 120 | 89 |
| Test | 71 | 25 | 44 | 27 | 16 | 24 | 31 |

**Test databases (tasks):** firebase (9), f1 (9), modern_data (7), world_bank (6), san_francisco_plus (5), census_bureau_international (3), mitelman (3), E_commerce (3), California_Traffic_Collision (3), chinook (3), ghcn_d (2), covid19_open_data (2), bls (2), CYMBAL_INVESTMENTS (2), Pagila (2), and one task each from new_york_ghcn, gbif, sunroof_solar, nhtsa_traffic_fatalities_plus, TCGA_bioclin_v0, HTAN_1, bbc, libraries_io, hacker_news and irs_990.

Difficulty labels follow the Spider 2.0 rule (whitespace tokens of the gold query: fewer than 80 easy, 80–159 medium, 160 or more hard), assigned in this thesis (Section 3.8).

---

# Appendix F. Reproduction

The commands below are taken from the scripts' argument parsers and from the arguments recorded in the run logs. Hosts, ports and keys are read from environment variables and are not reproduced here. The training script connects to the GPU instance over SSH, starts the vLLM sampling server on GPU 0 and the training server on GPU 1 if they are not running, and loads each new adapter into vLLM after every update. Iteration 1 was run with the code at commit 9ba4f7c4, with three stages of 30 steps and at most 32 trained steps per task.

```bash
# 1. Local machine: Spider 2.0-Lite data and the database-disjoint split
cd Spider2/methods/spider-agent-lite
python3.11 spider_agent_setup_lite.py
python3.11 split_dataset.py --split_by db        # train ratio 0.8, seed 42
export OPENAI_API_KEY=...                        # GPT-4o-mini for context summaries
export VLLM_IP=... VLLM_PORT=...                 # SSH address of the GPU instance

# 2. GPU instance (image vllm/vllm-openai:v0.31.0, two 48 GB GPUs)
pip install --ignore-installed blinker
pip install --no-cache-dir flask peft bitsandbytes accelerate safetensors
pip install --no-deps torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/cu130
pip install --no-deps fla-core flash-linear-attention causal-conv1d
hf download Qwen/Qwen3.8-27B
hf download cyankiwi/Qwen3.8-27B-AWQ-INT4
mkdir -p /workspace          # then copy local_server.py (training server) here

# 3. Local machine: iteration 2 training, in segments of up to 20 tasks
#    (gradient accumulation 16 for the first 20 tasks, 4 afterwards)
COMMON="--train --no_sf --dataset_path examples/spider2-lite-train-bydb.jsonl \
    --ssh_host $VLLM_IP --ssh_port $VLLM_PORT \
    --num_rollouts 8 --parallel_rollouts 8 --temperature 0.9 \
    --clip_eps 0.2 --beta 0.0 --adv_norm none \
    --max_stage1_steps 30 --max_plan_steps 5 --max_stage3_steps 20 \
    --max_train_steps 48 --split_train 8,8,32"
python3 run_agemem_training.py $COMMON --learning_rate 1e-5 --max_tasks 20 \
    --gradient_accumulation_steps 16
python3 run_agemem_training.py $COMMON --learning_rate 1e-5 --max_tasks 20 \
    --gradient_accumulation_steps 16 --continue_from <previous run folder>
python3 run_agemem_training.py $COMMON --learning_rate 1e-5 --max_tasks 20 \
    --gradient_accumulation_steps 4 --continue_from <previous run folder>

# 4. Repeated-training experiment (Section 4.5): 3 training rounds and
#    1 evaluation round, every rollout starting from an empty memory
python3 run_agemem_training.py $COMMON --learning_rate 3e-5 \
    --gradient_accumulation_steps 4 \
    --task_id local170,local169,local007,local100,bq230 \
    --rounds 3 --eval_round --freeze_memory \
    --resume_adapter <final adapter of iteration 2>
python3 summarize_rounds.py <run folder>

# 5. Evaluation of the plain Spider-Agent: four runs of 71 test tasks
for r in r0 r1 r2 r3; do
  python3 run.py --model vllm/qwen-27b --suffix $r --no_sf \
      --dataset_path ./examples/spider2-lite-test-bydb.jsonl \
      --max_steps 30 --max_memory_length 10 --temperature 0.7 \
      --max_tokens 16384 --output_dir <eval folder> &
done; wait
python3 eval_spider_agent.py --output_dir <eval folder> \
    --runs qwen-27b-r0,qwen-27b-r1,qwen-27b-r2,qwen-27b-r3
```
