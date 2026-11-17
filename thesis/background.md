# 2. Background and Related Work

<!-- Draft. [CITE] = reference needed; [VERIFY] = confirm against the source. The figures in
     Tables 2.1 and 2.2 are copied from Tables 5 and 4 of the Spider 2.0 paper. -->

This chapter reviews the benchmarks against which text-to-SQL methods are measured (Section 2.1), the main families of methods (Section 2.2), and their performance on Spider 2.0 together with the benchmark's error analysis (Section 2.3). It then reviews the two lines of work on which the method of this thesis builds: memory for LLM agents (Section 2.4) and reinforcement learning for LLMs (Section 2.5). Section 2.6 positions the thesis relative to this work.

## 2.1 Text-to-SQL Benchmarks

**Spider 1.0** [CITE] is a cross-domain benchmark of about 10,000 questions over 200 databases, in which the databases used for evaluation do not occur in training [VERIFY: counts]. Its databases are small, with a handful of tables each, and its queries are written in a single SQL dialect. Spider 1.0 became the standard benchmark for text-to-SQL, and current methods reach execution accuracies above 85% on it.

**BIRD** [CITE] adds realism in the data rather than in the schema: its 95 databases are larger and contain noisy values, and many questions require external knowledge, such as the definition of a domain-specific measure, which is supplied as a hint [VERIFY: counts]. Execution accuracies on BIRD are lower, in the range of 56–67% for the methods in Table 2.1.

**Spider 2.0** [CITE] was designed to reflect enterprise data workflows. Its 632 tasks are drawn from real analytics use cases on databases hosted in BigQuery and Snowflake as well as local SQLite and DuckDB files. The databases are large — schemas frequently contain hundreds of tables and over a thousand columns — and contain nested and repeated fields, date-sharded tables and dialect-specific functions. Many tasks require several dependent queries or post-processing, and some refer to external documentation. Two text-to-SQL variants are derived from it: Spider 2.0-Lite (547 tasks across BigQuery, Snowflake and SQLite) and Spider 2.0-Snow (547 tasks, all hosted in Snowflake). Correctness is determined by executing the predicted query, or reading the produced result, and comparing the result table with that of a reference query on task-specific columns. Each task carries a difficulty label of easy, medium or hard, assigned according to the length of the reference query [VERIFY: criterion].

## 2.2 Text-to-SQL Methods

Approaches to text-to-SQL with LLMs fall into three families.

**Prompting pipelines.** These methods decompose the task into stages and prompt a general-purpose model for each. DIN-SQL [CITE] classifies the question by complexity, links it to the relevant schema elements and generates the query in stages, followed by self-correction. DAIL-SQL [CITE] focuses on the selection and representation of in-context examples, choosing demonstrations by similarity of both question and query skeleton. Both reached state-of-the-art results on Spider 1.0 with GPT-4.

**Multi-step and agentic pipelines.** CHESS [CITE] addresses large schemas explicitly. It retrieves relevant values and column descriptions, prunes the schema to the elements needed for the question, generates candidate queries and selects among them with generated unit tests. It was developed for BIRD, where it reached the top of the leaderboard at the time of publication.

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

**Error analysis.** The authors of Spider 2.0 categorised the failures of the agent on a sample of tasks [CITE]. The most frequent causes they report are errors in schema linking (selecting wrong or incomplete tables and columns), erroneous data processing and analysis (misunderstanding what the data contain or how a measure should be computed), errors in joins and in planning multi-step solutions, misuse of dialect-specific functions, and failures to use the provided external knowledge [VERIFY: category names and their shares from the paper]. Few failures stem from SQL syntax. The difficulty of Spider 2.0 thus lies in understanding a large and unfamiliar database and in planning, which are the capabilities an agent with persistent memory and a verified plan is meant to support.

**Subsequent progress.** Spider 2.0 has an active public leaderboard, and later systems built on newer models have reported substantially higher accuracies than those in Table 2.2 [CITE: leaderboard] [VERIFY: current figures]. Open models of recent generations have also improved: in our own experiments, Spider-Agent with Qwen3.8-27B solves 45.4% of the attempts on the 71 non-Snowflake tasks of our test split (Chapter 4). Because that split is a subset and uses a different model, the figure is not directly comparable with Table 2.2, but it shows that the benchmark remains far from solved while being within reach of open models.

## 2.4 Memory for LLM Agents

An LLM agent's working memory is its context window, which is bounded and degrades as it fills [CITE: long-context degradation]. Several lines of work add memory beyond the context. Retrieval-augmented generation [CITE] retrieves external documents into the prompt but does not let the model decide what to store. MemGPT [CITE] treats the context as main memory and lets the model move information to and from an external store through function calls, in the manner of an operating system. Reflexion [CITE] stores verbal reflections on failed attempts and conditions later attempts on them.

AgeMem [CITE] unifies long-term and short-term memory management as actions of the agent's own policy: the agent can add, update, delete and retrieve long-term memories, and summarise or filter its context, and these actions are trained with reinforcement learning. Training proceeds through a three-stage curriculum in which the agent first builds long-term memory, then manages its context under injected distractors, and finally solves the task, with a reward that combines task success with terms for memory quality and context management. The first iteration of the method in this thesis adapts this design to text-to-SQL (Section 3.5).

## 2.5 Reinforcement Learning for LLMs

Reinforcement learning has become a standard stage in training LLMs. Reinforcement learning from human feedback [CITE] optimises a policy against a learned reward model with Proximal Policy Optimisation (PPO) [CITE], which constrains each update through a clipped ratio between the new and old policy and estimates advantages with a learned value function.

For tasks whose outcome can be verified automatically, a learned reward model can be replaced by the verifier itself. Group Relative Policy Optimisation (GRPO) [CITE: DeepSeekMath] removes the value function: it samples a group of responses to the same prompt and uses each response's reward relative to the group mean as its advantage. GRPO with verifiable rewards underlies the reasoning gains of DeepSeek-R1 [CITE]. Subsequent analyses identified biases in the original objective. Dr. GRPO [CITE] shows that normalising advantages by the group standard deviation and losses by response length bias the optimisation, and removes both; DAPO [CITE] introduces token-level loss aggregation, asymmetric clipping and the removal of groups in which all responses receive the same reward. The objective used in this thesis follows these modifications (Section 3.4).

Reinforcement learning has also been applied to text-to-SQL, typically with execution correctness as the reward and a single query as the response [CITE: e.g. SQL-R1, Reasoning-SQL] [VERIFY: suitable references]. Training a multi-step, tool-using agent with reinforcement learning is less explored, because rewards arrive only at the end of long trajectories and each trajectory is expensive to sample.

## 2.6 Positioning of this Thesis

Existing methods for Spider 2.0 either prompt or fine-tune a model to produce a query, or run a fixed agent loop with a frozen model. This thesis instead trains the agent itself with reinforcement learning, in the setting where the benchmark shows the largest gap: long, exploratory trajectories over large unfamiliar schemas. It combines three elements that have not, to our knowledge, been combined for this task: an agent-managed long-term memory following AgeMem, GRPO training on a 27-billion-parameter open model with an execution-based reward, and symbolic checks that ground the agent's plan in the schema and the observed data. The evaluation is database-disjoint, so that neither the trained weights nor the persistent memory can carry knowledge of a test database.
