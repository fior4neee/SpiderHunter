# 3. Methodology

<!-- Draft written from the code: iteration 1 from commit 9ba4f7c4, iteration 2 from branch `planning`.
     [CITE] = reference needed; [VERIFY] = confirm before submission. -->

This chapter describes SpiderHunter, the agent and training pipeline proposed in this thesis, and the protocol used to evaluate it. SpiderHunter was developed in two iterations. Sections 3.1 to 3.4 describe what the two share: the task, the agent and its memory, the model, and the policy-gradient objective. Section 3.5 describes the first iteration, which was trained on the full training set and evaluated on the test set. Section 3.6 states the limitations observed in it, and Section 3.7 describes the second iteration that was designed in response. Section 3.8 gives the data and evaluation protocol.

## 3.1 Problem Formulation

I consider text-to-SQL as an interactive task. Given a natural-language question $q$ and a database $\mathcal{D}$ that is accessible only through tools, an agent must produce a result table $\hat{y}$ (written to `result.csv`) that matches the reference result $y^{*}$ obtained by executing a gold query on $\mathcal{D}$. The agent is a language-model policy $\pi_\theta$ that, at step $t$, receives a context $C_t$ (system prompt, question, and the history of its own actions and the resulting observations) and emits a response containing a free-text thought and exactly one action $a_t$. The environment executes $a_t$ and returns an observation $o_{t+1}$. An episode $\tau$ ends when the agent issues a terminating action or exhausts its step budget.

In addition to the short-term context $C_t$, the agent maintains a long-term memory $M_t$, an external store of text entries that it reads and writes through dedicated actions. The research question is whether $\pi_\theta$ can be trained with reinforcement learning to manage $C_t$ and $M_t$, and to solve the task with their help, more effectively than the same model without training.

## 3.2 Agent

### 3.2.1 Base agent and action space

The SpiderHunter agent extends Spider-Agent [CITE], the reference agent released with Spider 2.0 [CITE]. Each rollout runs in an isolated container whose working directory holds the task's database files or schema descriptions. The action space comprises five groups:

| Group | Actions | Purpose |
|---|---|---|
| Environment | `Bash`, `CreateFile`, `EditFile` | Inspect files, run scripts, write the answer |
| Database | `LOCAL_DB_SQL`, `BIGQUERY_EXEC_SQL` | Execute SQL on SQLite and BigQuery databases |
| Long-term memory | `Add_memory`, `Update_memory`, `Delete_memory`, `Retrieve_memory` | Write to and read from $M_t$ |
| Short-term context | `Summary_context`, `Filter_context` | Compress or prune $C_t$ |
| Control | `Terminate`; `Submit_plan` (iteration 2 only) | End a stage; submit a structured plan |

Individual observations are truncated at 40,000 characters. In the reported experiments, the model also receives only the system prompt, the latest observation and about ten of the most recent turns, so older messages are removed even when the context window has room for them. Both limits apply to Spider-Agent and to SpiderHunter. In an early test with Spider-Agent and GPT-4o, results were cut off at the first of these limits, and this was a crucial motivation for adding agentic memory to Spider-Agent. Memory cannot restore text that was cut off before the agent saw it, but it can keep information that would later drop out of the history.

If the agent repeats an identical action it is warned once; a second repetition ends the episode. If the agent terminates the final stage without having written `result.csv`, it receives one reminder and two additional steps.

### 3.2.2 Long-term memory

$M_t$ is a vector store. Each entry consists of a text string and its embedding from a sentence encoder (`all-mpnet-base-v2`) [CITE]. `Retrieve_memory(query, k)` returns the $k$ entries with the highest cosine similarity to the query ($k = 3$ by default). `Add_memory` is guarded by a duplicate check: a new entry is rejected if its cosine similarity to an existing entry is at least 0.85 or their token-level Jaccard similarity is at least 0.70, and the agent is shown the existing entry instead. After each successful insertion the observation lists the nearest existing entries so that the agent can avoid redundancy.

The memory is persistent across tasks. Every rollout of a task starts from the same snapshot of the memory bank; after the task, the entries added by its rollouts are merged into the bank, which is then carried to the next task. The bank therefore grows over the course of a run. At evaluation the bank starts empty and accumulates over the test tasks in the same way, so no entry written during training is available at test time. Results may therefore depend on task order. Both memory-agent systems ran the test tasks in the same order, and other orders were not tested.

### 3.2.3 Short-term context management

`Filter_context` removes from $C_t$ the messages whose embedding similarity to a stated criterion is at least 0.35. `Summary_context` replaces a span of the dialogue with a summary produced by an auxiliary language model (GPT-4o-mini, called through the OpenAI API; if the call fails, the span is replaced by a truncated copy, which did not occur in the reported runs). The system prompt is always retained.

## 3.3 Model and Training Infrastructure

The policy is Qwen3.8-27B [CITE] with a LoRA adapter [CITE] of rank 16 ($\alpha = 32$, dropout 0.05) on the attention and feed-forward projection matrices. Sampling and training run on two separate 48 GB GPUs:

- **Sampling.** The model is served with vLLM [CITE] using the 4-bit AWQ checkpoint `cyankiwi/Qwen3.8-27B-AWQ-INT4` [CITE], with a context window of 32,768 tokens and up to 16,384 generated tokens per step. Adapters are loaded at run time.
- **Training.** The original weights are loaded with 4-bit NF4 quantisation and double quantisation [CITE: QLoRA], with bfloat16 computation and gradient checkpointing.

Sampling and training therefore use two different 4-bit quantisations of the same weights, AWQ and NF4, which assign slightly different probabilities to the same tokens. Two consequences follow. The policy that generates the rollouts is not exactly the policy that is optimised, and the adapter, which is trained against the NF4 weights, is applied to the AWQ weights during sampling. To keep the clipped objective (Section 3.4) consistent, the old-policy probabilities in the ratio are recomputed on the training model before each update instead of being taken from the sampling server; the remaining discrepancy between the two models is reported with the results (Section 4.2). All systems in the test-set comparison are served from the same AWQ checkpoint, so the mismatch cannot explain the difference between Spider-Agent and the memory agent with the base model, neither of which uses the adapter. It may affect the result of the trained adapter, which was trained against the NF4 weights but evaluated on the AWQ weights; this effect was not measured. After each update the new adapter is loaded into the sampling server, and a check on a fixed prompt confirms that its output probabilities differ from those of the base model before the next task begins. The limits of this check are described in Section 4.2.

## 3.4 Policy Optimisation

Both iterations use the same objective and differ only in the reward (Sections 3.5.2 and 3.7.3) and in which steps are trained (Sections 3.5.3 and 3.7.4).

**Group-relative advantages.** Training follows Group Relative Policy Optimisation (GRPO) [CITE]. For each task, $K = 8$ rollouts are sampled in parallel from the current policy at temperature 0.9, and each receives a terminal reward $R(\tau_k)$. The advantage of rollout $k$ is its reward relative to the group mean,

$$
A_k = R(\tau_k) - \frac{1}{K}\sum_{j=1}^{K} R(\tau_j),
$$

without division by the group standard deviation, following Dr. GRPO [CITE: Dr. GRPO], and is assigned to every step of $\tau_k$. Dividing by the standard deviation, as in the original GRPO objective, gives more weight to tasks whose rollouts nearly all agree, because their standard deviation is small, and so biases training by task difficulty. Considering only the correctness term ($\pm 0.6$), a rollout that fails on a task with 7 of 8 correct rollouts receives an advantage of $-1.05$ without the division but $-2.47$ with it, compared with $\pm 0.60$ and $\pm 0.94$ for a task with 4 of 8 correct. A task is skipped when all rollouts are correct or all are incorrect: in these cases the remaining variation in reward reflects style and not correctness.

**Objective.** For a step with context $C_t$ and response tokens $x_{1:L}$, let $\rho_\ell = \pi_\theta(x_\ell \mid C_t, x_{<\ell}) / \pi_{\theta_{\text{old}}}(x_\ell \mid C_t, x_{<\ell})$ be the token-level probability ratio. The loss is the clipped surrogate

$$
\mathcal{L}(\theta) = -\frac{1}{Z}\sum_{\ell=1}^{L} \min\!\big(\rho_\ell A_k,\; \operatorname{clip}(\rho_\ell,\, 1-\epsilon,\, 1+\epsilon)\, A_k\big),
\qquad \epsilon = 0.2,
$$

with a fixed normaliser $Z = 1024$ in place of the sequence length, so that longer responses are not down-weighted. No KL penalty is applied, following DAPO [CITE: DAPO] and Dr. GRPO [CITE: Dr. GRPO], which both omit it: DAPO argues that when a long-reasoning model is trained, its distribution is expected to move far from the initial model, so the constraint is unnecessary, and Dr. GRPO sets its coefficient to zero throughout. The divergence of the adapted policy from the base model is computed on a subset of steps and is used for monitoring only.

**Update.** The selected steps of a task are processed once. Parameters are updated with AdamW at a learning rate of $10^{-5}$ with gradient-norm clipping at 1.0.

## 3.5 SpiderHunter Iteration 1: Staged Memory Curriculum

The first iteration follows the three-stage progressive design of AgeMem [CITE], in which each stage exercises one memory skill in isolation before the final stage combines them.

### 3.5.1 Rollout

**Stage 1: long-term memory construction ($\tau^{(1)}$, 30 steps).** The question is withheld. The agent explores the working directory and the database and is instructed to store reusable, procedural knowledge in $M_t$, for example how to unnest a nested field or convert a timestamp, and not to store raw column lists.

**Stage 2: short-term context control under distractors ($\tau^{(2)}$, 30 steps).** The context is reset to the system prompt, and four distractor messages are injected. The distractors are generated by a language model conditioned on the question, under the constraints that they share no entity with it, read as plausible user turns, and cover distinct topics. The same distractors are used for all $K$ rollouts of a task. The agent must identify and remove the irrelevant content with `Filter_context` or `Summary_context`. The action space is not restricted in this stage; a `result.csv` written before Stage 3 is deleted.

**Stage 3: integrated task execution ($\tau^{(3)}$, 30 steps).** The agent receives the question, continues in the context left by Stage 2, and is instructed to retrieve from $M_t$ before writing and executing the query that produces the answer.

### 3.5.2 Reward

$$
R(\tau) = 0.6\, R_{\text{task}} + 0.2\, R_{\text{ctx}} + 0.2\, R_{\text{mem}} + P(\tau).
$$

- **Task reward.** $R_{\text{task}} = +1$ if $\hat{y}$ matches $y^{*}$ under the benchmark's execution-based comparison, and $-1$ otherwise.
- **Context reward.** $R_{\text{ctx}}$ is the mean of three terms. The compression term is one minus the fraction of a 16,000-token budget used by Stage 2's observations and responses, with tokens estimated as characters divided by four. The preventive term is computed over the whole rollout: it is 1 if the agent issued a context action (`Summary_context` or `Filter_context`) at any point; if it issued none, it is 0 when the context overflowed (an observation was truncated, or the estimated length exceeded the budget), and otherwise 1 when the compression term exceeds 0.5 and 0.5 when it does not. The preservation term is the share of the question's words longer than three letters, excluding a short stop list, that appear anywhere in Stage 2's observations and responses; text later removed by `Filter_context` still counts.
- **Memory reward.** $R_{\text{mem}} = 0.5\, R_{\text{storage}} + 0.25\, R_{\text{maint}} + 0.25\, R_{\text{rel}}$. $R_{\text{storage}}$ is the score given by a language-model judge that compares the entries added in the rollout with the supporting facts derived from the gold SQL. $R_{\text{maint}}$ is 1 if an update or deletion materially changed the store. $R_{\text{rel}}$ is the share of the gold query's tables, columns and functions that appear in the rollout's memories. For tasks without a gold query the storage and relevance terms are set to a constant.
- **Penalties.** $-0.3$ if Stage 3 exceeds 15 steps, and $-0.2$ if the text written to memory exceeds 2,000 tokens.

The weights guarantee that a correct rollout is always ranked above an incorrect one, since $2 \times 0.6 = 1.2$ exceeds the largest possible difference from all other terms ($0.9$).

### 3.5.3 Step selection and training configuration

Each update uses at most 32 steps of a task. Up to 30% of these are *final* steps, the last three Stage 3 steps of each rollout; the remainder are memory and context actions. Steps are drawn round-robin across rollouts. With 32 steps and gradient accumulation over 16, each update consists of two optimiser steps. The adapter was trained for one pass over the 269 training tasks.

## 3.6 Limitations Observed in Iteration 1

Analysis of the training logs of the first iteration identified five properties of the design that limit what the policy gradient can teach. They are stated here because they motivate the second iteration; the supporting measurements are given in Section 4.3.

1. **The trained steps were not the steps that solve the task.** Because final steps were taken from the end of each rollout, they were dominated by the terminating action, a fixed one-line response, and contained few query-writing steps. The remaining budget went to memory and context actions. Figure 3.x compares the composition of the trained steps with that of iteration 2 (`latex/figures/trained_steps.pdf`).
2. **The memory content did not match the reward's assumption.** Although Stage 1 asked for procedural knowledge with the question withheld, most stored entries were database-specific schema facts, and exploration could not be directed at what the question needed.
3. **Stage 2 trained a skill the task does not require.** Removing injected distractors is rewarded independently of the answer, and distractors do not occur in the task itself.
4. **Memory was not consequential.** Stage 2 reset the context, but its action space was not restricted and the question was visible, so the agent explored and solved the task there; Stage 3 continued in that context, so retrieving from $M_t$ was not necessary for solving the task (Section 5.1).
5. **Many tasks gave no usable learning signal.** When all eight rollouts of a task were correct, or all were incorrect, their rewards differed only in the memory and context terms, which reflect style rather than correctness, and the task was skipped; this happened for 106 of the 269 training tasks (Section 4.2; Figure 3.y, `latex/figures/task_outcomes.pdf`).

## 3.7 SpiderHunter Iteration 2: Question-Aware Exploration, Planning and Execution from Memory

The second iteration keeps the agent, the model and the objective, and changes the rollout, the reward and the selection of training steps so that (i) the question guides exploration, (ii) only what was stored in memory and the plan carries over to the stage in which the answer is derived, and (iii) the trained steps are those in which the answer is derived. Because of budget constraints, the second iteration was trained on 35 of the 269 training tasks instead of a full pass, and was not evaluated on the test set. This shorter run was used to check whether the redesign worked as intended and whether training showed early signs of improvement (Sections 4.4 and 4.5).

### 3.7.1 Rollout

The question $q$ is visible in all stages.

**Stage 1: question-aware exploration ($\tau^{(1)}$, 30 steps).** The agent explores the database with shell commands and targeted SQL, and stores verified, database-specific facts in $M_t$: the tables and columns the question requires, join keys, observed filter values, and confirmed quirks such as dates stored as strings. A `result.csv` produced in this stage is deleted.

**Stage 2: planning ($\tau^{(2)}$, 5 steps).** The agent must call `Submit_plan` with a structured plan. The plan format has five fields: the tables to read, the join keys, the filters with their literal values, the output columns, and the grain of the result (what one row represents). The join keys and filters may be empty, for example when the plan uses a single table or needs no filter. SQL and memory actions remain available so that a column or value can be confirmed, but shell and file actions are blocked. An SQL action can still save its result to a file, but any file created before Stage 3 is deleted (see Stage 3 below); in the reported runs no answer file was written in this stage. The stage ends when a plan is accepted (Section 3.7.2) or the budget is exhausted.

**Stage 3: task execution ($\tau^{(3)}$, 20 steps).** Before this stage the conversation is cleared to the system prompt, and every file the agent created during Stages 1 and 2 is removed from the working directory. The agent receives the question, its accepted plan, and an instruction to retrieve from $M_t$ before writing the query. The only information carried from the earlier stages is therefore what the agent chose to store in long-term memory and in its plan. This makes the memory actions of $\tau^{(1)}$ consequential for the outcome, and ensures that the steps of $\tau^{(3)}$ constitute the actual derivation of the answer.

In addition to the reminder of Section 3.2.1, the agent is warned when three steps remain and no `result.csv` exists, and receives two additional steps if the budget is exhausted without the file.

### 3.7.2 Rule-based checks

Two rule-based checks constrain the policy. Neither has access to the gold answer. Together they place symbolic verification inside the agent's loop, in the sense described in Section 2.6: a rule-based component checks what the policy produces and returns the violations it finds, and the policy decides how to revise.

**Plan validation.** A submitted plan is accepted only if (i) the tables, output columns and grain are given, and join keys are given when more than one table is listed; (ii) every table, join key and filter column exists in the task's schema; and (iii) every string-valued filter literal has appeared verbatim in an observation during the rollout. The third condition forces the agent to ground filter values in the data instead of guessing their spelling or format. A rejected plan is returned with the list of violations.

**Result check.** When the agent terminates Stage 3, `result.csv` is inspected for structural defects: an unreadable or empty file, a header with no rows, columns that are entirely null, exact duplicate rows, fewer columns than the plan's output columns, and more rows than an explicit "top $N$" in the question asks for. If defects are found the agent is told what they are and may revise, at most twice, with four additional steps each time.

### 3.7.3 Reward

$$
R(\tau) = 0.6\, R_{\text{task}} + 0.2\, R_{\text{mem}} + P(\tau).
$$

The context reward is removed together with the distractor stage, and the language-model judge and the maintenance term are removed from the memory reward, which becomes a single, deterministic relevance measure with per-step credit.

**Memory reward.** Let $G$ be the set of table names, column names and non-trivial functions extracted from the gold SQL. The `Add_memory` and `Retrieve_memory` steps of the rollout are traversed in order, and step $i$ is credited with the elements $G_i \subseteq G$ that appear in the stored (or retrieved) text and were not covered by an earlier step:

$$
R_{\text{mem}}(\tau) = \min\!\Big(1,\; \sum_{i} d_i \,\frac{|G_i|}{|G|}\Big).
$$

Repeating known content therefore earns nothing. To discourage indiscriminate schema dumps, an `Add_memory` step whose text mentions $m$ schema columns of which only $g$ are in $G$ is discounted by $d_i = (g + 5)/m$ whenever $m - g > 5$; otherwise $d_i = 1$. Rejected duplicates and entries that are later deleted score zero. For tasks without a gold query, $G$ is extracted from the final SQL of the rollouts in the group that produced a correct result; if there is none, $R_{\text{mem}}$ is set to a constant for all rollouts so that it does not affect the advantage.

**Penalties.** $-0.3$ if Stage 3 exceeds $N_{\max} = 20$ steps, $-0.2$ if the text written to memory exceeds 2,000 tokens, and $-0.1$ if the harness had to truncate the context before the agent had used a context-management action. With a Stage 3 budget equal to $N_{\max}$, the first term is inactive in the reported configuration. Correctness still dominates ($1.2$ against at most $0.8$).

### 3.7.4 Step selection and training configuration

Each update uses at most 48 steps, selected by class:

| Class | Definition | Quota |
|---|---|---|
| Solve | Stage 3 steps that query the database, run a script or write a file | 32 |
| Plan | Stage 2 steps (`Submit_plan` and confirming queries) | 8 |
| Memory | `Add_memory` / `Retrieve_memory` steps with positive per-step memory credit, from rollouts with $A_k > 0$ | 8 |

Within a class, steps are drawn round-robin across the $K$ rollouts so that successful and unsuccessful rollouts are both represented; solve steps are taken from the end of Stage 3 backwards. Shell commands that only inspect files, memory actions without credit, and all `Terminate` actions except the one that ends Stage 3 are excluded; that final `Terminate` is used only when no other step is available. Unused quota passes to the other classes and then to remaining exploration steps. A memory step is trained only when its rollout has positive advantage, so that a useful memory in a rollout that subsequently failed is not penalised.

Gradient accumulation was 16 steps for the first 20 tasks and 4 thereafter (3 and 12 optimiser steps per update, respectively). This iteration was trained on 35 of the training tasks (Section 4.4).

### 3.7.5 Summary of differences

Table 3.3 summarises the differences between the two iterations.

| | Iteration 1 | Iteration 2 |
|---|---|---|
| Question in Stage 1 | withheld | visible |
| Stage 1 instruction | store procedural, reusable knowledge | store database-specific facts for the question |
| Stage 2 | context control under injected distractors | structured plan, validated by rules |
| Stage 2 actions | unrestricted (the agent solved the task there) | SQL, memory and `Submit_plan` only; shell and file actions blocked |
| Context reset | before Stage 2 (Stage 3 continues in Stage 2's context) | before Stage 3; created files removed |
| Step budgets (S1 / S2 / S3) | 30 / 30 / 30 | 30 / 5 / 20 |
| Reward terms | task, context, memory (judge, maintenance, relevance) | task, memory (per-step relevance) |
| Rule-based checks | none | plan validation, result check |
| Steps per update | 32: final steps, memory and context actions | 48: solve 32, plan 8, memory 8 |
| Training data | 269 tasks, one pass | 35 tasks, one pass |

## 3.8 Data and Evaluation Protocol

**Dataset.** Experiments use Spider 2.0-Lite [CITE], which contains 547 tasks over BigQuery, Snowflake and SQLite databases. Tasks are split by database, so that no database in the test set occurs in training (435 training and 112 test tasks). This prevents schema knowledge from leaking to the test set through either the adapter weights or the persistent memory bank. Snowflake tasks are excluded, leaving 269 training tasks and 71 test tasks. The Snowflake databases are available only through a shared evaluation account provided by the benchmark's authors. Access to this account was obtained at the start of the study, and queries executed normally on 16 September 2026. From 24 September 2026 every query was rejected with the message that the account was suspended for lack of a payment method, and the same error was still returned on 12 October 2026. Neither a new registration nor contact with the maintainers restored access, and the benchmark's repository had earlier reported suspensions of this account [CITE: Spider 2.0 repository, https://github.com/xlang-ai/Spider2]. Snowflake tasks were therefore excluded from 30 September 2026 onwards.

| Split | Tasks | Easy | Medium | Hard | BigQuery | SQLite |
|---|---|---|---|---|---|---|
| Train | 269 | 60 | 120 | 89 | 161 | 108 |
| Test | 71 | 16 | 24 | 31 | 44 | 27 |

The released task file of Spider 2.0-Lite does not include difficulty labels. They were assigned in this thesis with the criterion of the Spider 2.0 paper (Section 2.1): the gold query is split on whitespace, and fewer than 80 tokens is easy, 80 to 159 medium, and 160 or more hard. The token counts were taken from the benchmark's evaluation file (`spider2lite_eval.jsonl`), which records the count (`toks`) for every task, including the 174 non-Snowflake tasks whose gold query is not in the public release. For the 166 non-Snowflake tasks with a public gold query, the recorded count equals the whitespace token count of the query in 164 cases, and all 340 labels agree with the criterion applied to the recorded counts.

**Metric.** Correctness is determined by the benchmark's execution-based evaluation, which compares `result.csv` with the gold result on the columns designated for each task, with or without regard to row order as the task specifies. A prediction may contain additional columns: it is correct if each gold column, or each designated column, matches one of its columns in value and number of rows. Each test task is attempted $K = 4$ times independently at temperature 0.7. I report pass@1, the mean fraction of correct attempts per task, and pass@4, the fraction of tasks with at least one correct attempt. pass@1 is therefore the execution accuracy averaged over the four attempts. pass@4 is reported because both training and inference-time selection depend on whether a correct answer lies among several samples: GRPO learns only from tasks whose sampled attempts differ in correctness (Section 3.4), and methods that select among sampled candidates by voting over execution results, such as ReFoRCE, report the analogous best-of-$k$ accuracy [CITE: ReFoRCE]. pass@4 is an upper bound on what such selection could achieve with four attempts, not the accuracy of a voting method, and it is not comparable with the single-attempt accuracies of the leaderboard.

**Systems compared.** (i) The unmodified Spider-Agent, without memory actions and with a budget of 30 steps; (ii) the SpiderHunter agent (iteration 1) with the base model and no adapter; and (iii) the same agent with the adapter trained on the full training set. All three use the same quantised model, number of attempts, temperature and grading procedure, so that differences can be attributed to the agent design (i versus ii) and to training (ii versus iii). Iteration 2 was not evaluated on the test split; it is assessed by its rollout success rate during training (Section 4.4) and by a repeated-training experiment on training tasks (Section 4.5).
