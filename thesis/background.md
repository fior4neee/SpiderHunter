# 2. Background and Related Work

<!-- Draft. [CITE] = reference needed; [VERIFY] = confirm against the source. The figures in
     Tables 2.1 and 2.2 are copied from Tables 5 and 4 of the Spider 2.0 paper. -->

This chapter reviews the benchmarks against which text-to-SQL methods are measured (Section 2.1), the main families of methods (Section 2.2), and their performance on Spider 2.0 together with the benchmark's error analysis (Section 2.3). It then reviews the two lines of work on which the method of this thesis builds: memory for LLM agents (Section 2.4) and reinforcement learning for LLMs (Section 2.5), followed by work that checks a model's output with rules (Section 2.6). Section 2.7 positions the thesis relative to this work.

## 2.1 Text-to-SQL Benchmarks

**Spider 1.0** [CITE] is a cross-domain benchmark of about 10,000 questions over 200 databases, in which the databases used for evaluation do not occur in training [VERIFY: counts]. Its databases are small, with a handful of tables each, and its queries are written in a single SQL dialect. Spider 1.0 became the standard benchmark for text-to-SQL, and current methods reach execution accuracies above 85% on it.

**BIRD** [CITE] adds realism in the data rather than in the schema: its 95 databases, 33.4 GB in total across 37 professional domains, are larger and contain noisy values, and many questions require external knowledge, such as the definition of a domain-specific measure, which is supplied with the question as a piece of evidence. Execution accuracies on BIRD are lower, in the range of 56–67% for the methods in Table 2.1.

**Spider 2.0** [CITE] was designed to reflect enterprise data workflows. Its 632 tasks are drawn from real analytics use cases on databases hosted in BigQuery and Snowflake as well as local SQLite and DuckDB files. The databases are large — schemas frequently contain hundreds of tables and over a thousand columns — and contain nested and repeated fields, date-sharded tables and dialect-specific functions. Many tasks require several dependent queries or post-processing, and some refer to external documentation. Two text-to-SQL variants are derived from it: Spider 2.0-Lite (547 tasks across BigQuery, Snowflake and SQLite) and Spider 2.0-Snow (547 tasks, all hosted in Snowflake). This thesis uses Spider 2.0-Lite and excludes its Snowflake tasks, because the shared Snowflake account provided by the benchmark's authors was suspended during the study (Section 3.8); the remaining 340 tasks use BigQuery and SQLite databases. Correctness is determined by executing the predicted query, or reading the produced result, and comparing the result table with that of a reference query on task-specific columns. The authors classify tasks by the length of the gold query: the query is split on whitespace, and tasks with fewer than 80 tokens are labelled easy, 80 to 159 medium, and 160 or more hard. The released task file of Spider 2.0-Lite does not include these labels, so this thesis assigned them by the same criterion (Section 3.8).

## 2.2 Text-to-SQL Methods

Approaches to text-to-SQL with LLMs are numerous. The methods evaluated in the Spider 2.0 paper, which are also those shown in Table 2.1, are grouped here into three families.

**Prompting pipelines.** These methods decompose the task into stages and prompt a general-purpose model for each. DIN-SQL [CITE] classifies the question by complexity, links it to the relevant schema elements and generates the query in stages, followed by self-correction. DAIL-SQL [CITE] compares ways of representing the question and of selecting and organising in-context examples, and chooses demonstrations by the similarity of both the question and the query skeleton. Both reached the top of the Spider 1.0 leaderboard at the time of publication: DIN-SQL with GPT-4 at 85.3% and DAIL-SQL with GPT-4 and self-consistency at 86.6% execution accuracy [CITE: Spider 1.0 leaderboard].

**Multi-step and agentic pipelines.** CHESS [CITE] addresses large schemas explicitly. It retrieves relevant values and column descriptions, prunes the schema to the elements needed for the question, generates candidate queries and, in its latest version, selects among them with generated unit tests. It reported state-of-the-art results on BIRD at the time of its first publication.

**Fine-tuned models.** CodeS [CITE] is a family of open models from 1 to 15 billion parameters obtained by incremental pre-training on SQL-related data and fine-tuning on text-to-SQL pairs, with schema filtering and value retrieval at inference time. Fine-tuning brings small open models close to prompted proprietary models on Spider 1.0 and BIRD.

Table 2.1 shows how these methods transfer to Spider 2.0.

**Table 2.1.** Execution accuracy of established methods on four benchmarks, from the Spider 2.0 paper [CITE].

| Method | Spider 1.0 | BIRD | Spider 2.0-Snow | Spider 2.0-Lite: Easy | Medium | Hard | Overall |
|---|---|---|---|---|---|---|---|
| DIN-SQL + GPT-4o | 85.3% | 55.9% | 0.00% | 5.79% | 0.43% | 0.00% | 1.46% |
| DAIL-SQL + GPT-4o | 86.6% | 57.4% | **2.20%** | **13.20%** | **5.58%** | **1.24%** | **5.68%** |
| CHESS + GPT-4o | 87.2% | **66.7%** | 1.28% | 9.92% | 3.00% | **1.24%** | 3.84% |
| SFT CodeS-15B | 85.4% | 59.3% | 0.00% | 1.65% | 0.86% | 0.00% | 0.73% |

All four methods reach 85–87% on Spider 1.0 and 56–67% on BIRD, but no more than 5.7% on Spider 2.0-Lite and 2.2% on Spider 2.0-Snow. The ranking of the methods also changes: CHESS, the strongest on both earlier benchmarks, is outperformed by DAIL-SQL on Spider 2.0. Methods tuned to earlier benchmarks thus do not transfer to the enterprise setting.

## 2.3 Agents on Spider 2.0

Because a single prompt cannot hold a schema of thousands of columns, the authors of Spider 2.0 also released Spider-Agent [CITE], a ReAct-style [CITE] agent that interacts with the database through tools. At each step the model produces a thought and one action — a shell command, a file operation, an SQL query against the database, or termination — and receives the result as an observation. The agent can therefore explore the schema files, sample data and test partial queries before writing its answer.

**Table 2.2.** Execution accuracy of models within Spider-Agent, by difficulty, from the Spider 2.0 paper [CITE].

| Model | Lite: Easy | Medium | Hard | Overall | Snow: Easy | Medium | Hard | Overall |
|---|---|---|---|---|---|---|---|---|
| o1-preview | 33.59% | 23.58% | 15.03% | 23.22% | 39.84% | 21.14% | 15.61% | **23.77%** |
| o3-mini | 32.03% | 26.02% | 13.87% | **23.40%** | 31.25% | 18.29% | 11.56% | 19.20% |
| Claude-3.5-Sonnet | 26.56% | 15.85% | 6.94% | 15.54% | 25.00% | 16.26% | 7.51% | 15.54% |
| GPT-4o | 22.66% | 13.41% | 5.78% | 13.16% | 24.22% | 11.38% | 6.94% | 12.98% |
| DeepSeek-V3 | 19.53% | 6.50% | 4.05% | 8.78% | 20.31% | 6.1% | 4.05% | 8.78% |
| Qwen2.5-Coder | 13.89% | 4.17% | 3.38% | 5.30% | 11.72% | 4.47% | 2.31% | 5.48% |

The agentic setting more than doubles the accuracy of GPT-4o relative to the best prompting pipeline (13.2% against 5.7% on Spider 2.0-Lite), which indicates that interaction with the database is itself a major factor. Accuracy nonetheless remains below a quarter for every model, falls steeply with difficulty, and is lowest for the open model, Qwen2.5-Coder, at 5.3%.

**Error analysis.** The authors of Spider 2.0 analysed the failures of Spider-Agent and drew three conclusions [CITE]. First, the agent struggles to interpret databases with nested schemas, such as BigQuery tables with nested and repeated fields. Second, its performance drops when a task requires external documentation, such as the definition of a domain-specific measure. Of the 340 non-Snowflake Spider 2.0-Lite tasks used in this thesis, 55 come with an external document, and 38 of these are labelled hard. On the 12 such tasks in the test split, Spider-Agent with Qwen3.8-27B solved 8.3% of attempts, against 53.0% on the other 59 (Section 4.1), although the two groups also differ in difficulty. Third, the agent struggles with project-level tasks, which require changes to a data-transformation project rather than an answer to a single question; these tasks belong to the full Spider 2.0 and are not part of Spider 2.0-Lite. Figure 2.1 breaks the failures down by category: erroneous data analysis accounts for 35.5% and wrong schema linking for 27.6%, while syntax errors account for only 7.4%. The difficulty of Spider 2.0 thus lies in understanding a large and unfamiliar database and in planning, which are the capabilities an agent with persistent memory and a verified plan is meant to support.

**Figure 2.1.** Error categories of Spider-Agent on Spider 2.0, from the Spider 2.0 paper [CITE] (`latex/figures/Spider2-ErrorAnalysis.png`).

**Subsequent progress.** Spider 2.0 has an active public leaderboard, and later systems built on newer models have reported substantially higher accuracies than those in Table 2.2 [CITE: leaderboard] [VERIFY: current figures]. Open models of recent generations have also improved: in my own experiments, Spider-Agent with Qwen3.8-27B solves 45.4% of the attempts on the 71 non-Snowflake tasks of my test split (Chapter 4). Because that split is a subset and uses a different model, the figure is not directly comparable with Table 2.2, but it shows that the benchmark remains far from solved while being within reach of open models.

## 2.4 Memory for LLM Agents

An LLM agent's working memory is its context window, which is bounded and degrades as it fills [CITE: long-context degradation]. Several lines of work add memory beyond the context. Retrieval-augmented generation [CITE] retrieves external documents into the prompt but does not let the model decide what to store. MemGPT [CITE] treats the context as main memory and lets the model move information to and from an external store through function calls, in the manner of an operating system. Reflexion [CITE] stores verbal reflections on failed attempts and conditions later attempts on them.

AgeMem [CITE] unifies long-term and short-term memory management as actions of the agent's own policy: the agent can add, update, delete and retrieve long-term memories, and summarise or filter its context, and these actions are trained with reinforcement learning. Training proceeds through a three-stage curriculum in which the agent first builds long-term memory, then manages its context under injected distractors, and finally solves the task, with a reward that combines task success with terms for memory quality and context management. The first iteration of the method in this thesis adapts this design to text-to-SQL (Section 3.5).

## 2.5 Reinforcement Learning for LLMs

Reinforcement learning has become a standard stage in training LLMs. Reinforcement learning from human feedback [CITE] optimises a policy against a learned reward model with Proximal Policy Optimisation (PPO) [CITE], which constrains each update through a clipped ratio between the new and old policy and estimates advantages with a learned value function.

For tasks whose outcome can be verified automatically, a learned reward model can be replaced by the verifier itself. Group Relative Policy Optimisation (GRPO) [CITE: DeepSeekMath] removes the value function: it samples a group of responses to the same prompt and uses each response's reward relative to the group mean as its advantage. GRPO with verifiable rewards underlies the reasoning gains of DeepSeek-R1 [CITE]. Subsequent analyses identified biases in the original objective. Dr. GRPO [CITE] shows that normalising advantages by the group standard deviation and losses by response length bias the optimisation, and removes both; DAPO [CITE] introduces token-level loss aggregation, asymmetric clipping and the removal of groups in which all responses receive the same reward. The objective used in this thesis draws on both: following Dr. GRPO it does not divide advantages by the group standard deviation or losses by response length, and following DAPO it aggregates the loss over tokens and skips groups in which all responses receive the same reward, while keeping a symmetric clipping range (Section 3.4).

Reinforcement learning has also been applied to text-to-SQL with GRPO, using execution correctness against the gold query as the main reward, often combined with auxiliary rewards for format, syntax or schema linking, and a single query as the response [CITE: SQL-R1; Reasoning-SQL]. More recent work trains multi-turn, tool-using agents that execute queries against the database during an episode [CITE: MTIR-SQL; MARS-SQL; SQL-Trail; TRUST-SQL], evaluated on benchmarks such as Spider 1.0 and BIRD. HarnessSQL [CITE: HarnessSQL] trains Qwen3 models of 8 and 14 billion parameters on Spider 2.0-SQLite, the 135 SQLite tasks of Spider 2.0-Lite: it first fine-tunes them on verified multi-turn trajectories produced by a larger teacher model and then applies execution-reward RL. Its training tasks are generated from the same databases as its test tasks, so its evaluation is not database-disjoint. In this multi-turn setting the reward often arrives only at the end of a long trajectory, and each trajectory is expensive to sample.

## 2.6 Verifying Model Output in Text-to-SQL

Some errors in a generated query can be detected without knowing the intended answer: the query may fail to parse or execute, refer to tables or columns that do not exist, or return an empty result. Several lines of work use checks of this kind, applied by a component separate from the language model.

**Constraining generation.** PICARD [CITE] constrains decoding with an incremental parser that rejects tokens leading to syntactically invalid SQL or to identifiers absent from the schema, so that only well-formed candidates survive the search. The model is unchanged; the constraint is enforced by rules.

**Using execution.** Execution-guided decoding [CITE] executes partial or candidate queries during generation and discards those that fail or return empty results. Later methods execute complete candidates and select among them. Self-consistency selects the answer that occurs most often across sampled responses [CITE], and in text-to-SQL this takes the form of voting over execution results [CITE]. CHESS (Section 2.2) selects among candidates with generated unit tests, and ReFoRCE [CITE: Deng et al., arXiv 2502.00675] combines voting over execution results with the refinement of queries that fail or return empty results (Section 5.4). The self-correction stage of DIN-SQL (Section 2.2) is a prompt-based counterpart, in which the model reviews its own query without an external check.

**Grounding in the database.** The error analysis of Spider 2.0 (Section 2.3) attributes many failures to schema linking and to misunderstanding the data. Checking that a query's identifiers exist in the schema, or that a filter value occurs in the data, addresses part of this class of error after the query is written. Value retrieval in CHESS and CodeS (Section 2.2) addresses it before, by supplying the model with actual values from the database.

**Relation to neurosymbolic AI.** The combination of neural models with symbolic components is the subject of neurosymbolic AI [CITE: Garcez and Lamb]. Kautz [CITE: Kautz 2022] distinguishes six ways of combining the two. In Symbolic[Neuro], a symbolic problem solver calls a neural network as a subroutine, as Monte Carlo tree search calls a neural evaluator in AlphaGo. In Neuro[Symbolic], the reverse holds: a neural system remains in control and calls a symbolic reasoning engine as a subroutine, deciding itself when to invoke it, and Kautz suggests a reinforcement-learning agent whose actions include starting the symbolic engine as a natural instantiation. The methods above pair a neural generator with a rule-based check of its output against a parser, the schema or the data. None of them represents knowledge symbolically or reasons with it, which is the stronger sense of the term: the integration of neural learning with symbolic knowledge representation and logical reasoning [CITE: Garcez and Lamb]. The checks used in this thesis (Section 3.7.2) follow the Neuro[Symbolic] pattern in form. The database engine that executes the agent's queries is itself a symbolic component, so the Neuro[Symbolic] shape alone does not distinguish SpiderHunter from the plain agent; what it adds are explicit constraints on what a valid plan and a well-formed result must satisfy. The agent, a policy trained with reinforcement learning, invokes the plan validation by submitting a plan and the result check by terminating, and the violations are returned to it as feedback, which is also part of the trajectories on which it is trained. Their symbolic component, however, verifies necessary conditions rather than reasoning towards a solution, which is the role Kautz assigns to it.

## 2.7 Positioning of this Thesis

Most methods evaluated on Spider 2.0 prompt or fine-tune a model to produce a query, or run a fixed agent loop with a frozen model, and the reinforcement learning of multi-turn text-to-SQL agents has mostly been evaluated on earlier benchmarks or, in the case of HarnessSQL, without separating training and test databases (Section 2.5). This thesis trains the agent itself with reinforcement learning on Spider 2.0-Lite, in the setting where the benchmark shows the largest gap: long, exploratory trajectories over large unfamiliar schemas. It combines three elements that have not, to my knowledge, been combined for this task: an agent-managed long-term memory following AgeMem, GRPO training on a 27-billion-parameter open model with an execution-based reward, and rule-based checks that ground the agent's plan in the schema and the observed data. The evaluation is database-disjoint, so that neither the trained weights nor the persistent memory can carry knowledge of a test database.
