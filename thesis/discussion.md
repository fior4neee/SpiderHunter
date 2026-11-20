# 5. Discussion

<!-- Draft. Interpretations are marked as such where no experiment isolates the cause.
     [CITE] = reference needed; [VERIFY] = confirm before submission. -->

The results of Chapter 4 answer the research question in the negative for the setting studied: neither the memory scaffold nor GRPO training improved the accuracy of Qwen3.8-27B on held-out Spider 2.0-Lite tasks, and the unmodified Spider-Agent with the same model scored highest. This chapter discusses why. Section 5.1 considers why the plain agent was not outperformed, Section 5.2 why reinforcement learning did not improve the agent, and Section 5.3 the role of the memory and of the rule-based checks. Section 5.4 compares the approach with the methods that lead the Spider 2.0-Lite leaderboard, and Section 5.5 draws implications for the evaluation of agent methods on Spider 2.0. Section 5.6 states the limitations of the study and Section 5.7 outlines future work.

## 5.1 Why the Plain Agent Scores Highest

The unmodified Spider-Agent reached 45.4% pass@1 on the test split, against 43.3% for the SpiderHunter agent with the same model and 42.6% after training (Table 4.1). The differences are not significant, so the data do not show that the scaffold harms the agent. They do show that it did not help, although it used about three times as many steps per attempt. To understand why, Table 5.1 compares how the plain agent and the SpiderHunter agent (iteration 1, base model) spent their steps on the test tasks.

**Table 5.1.** Use of steps on the 71 test tasks (284 attempts per system; means per attempt). SQL queries are `LOCAL_DB_SQL` and `BIGQUERY_EXEC_SQL` actions. For the SpiderHunter agent, "question-directed" covers Stages 2 and 3, in which the question is visible.

| | Spider-Agent | SpiderHunter (iteration 1, base model) |
|---|---|---|
| Steps per attempt | 17.4 | 50.7 (Stage 1: 27.0, Stage 2: 12.9, Stage 3: 10.8) |
| Attempts that used the full budget | 13% (30 steps) | 61% of Stage 1 (30 steps) |
| SQL queries without the question | — | 9.3 (Stage 1) |
| SQL queries with the question | 9.0 | 9.7 (Stage 2: 5.4, Stage 3: 4.3) |
| SQL queries with the question, hard tasks | 11.4 | 13.1 |
| `Retrieve_memory` calls in Stage 3 | — | 0.9 |
| Answer file written in Stage 2 and deleted | — | 61% |

Three observations follow from the table. No ablation isolates their effect on accuracy, so the explanations built on them are interpretations rather than findings.

**Stage 1 and the memory did not reduce the work needed once the question was known.** The SpiderHunter agent explored for 27.0 steps without the question, and exhausted the Stage 1 budget in 61% of attempts. The context was then reset before Stage 2, so that what it had learned could reach the later stages only through the memory. Stage 3 typically called `Retrieve_memory` once, and 74.7% of the entries returned (867 of 1,161) came from the bank accumulated over earlier test tasks rather than from the attempt's own exploration. Once the question was visible, the agent ran 9.7 SQL queries, slightly more than the 9.0 that the plain agent needed for the whole attempt (13.1 against 11.4 on hard tasks). The exploration in Stage 1 and the memory built from it therefore did not save the agent any question-directed work. They added steps, but no measurable knowledge.

**The question-directed work was split across a stage boundary.** Stage 2 was intended for context control under injected distractors, but its action space was not restricted (Section 3.5.1), and the agent used it to solve the task. It ran 5.4 SQL queries in Stage 2 on average, and in 61% of attempts it wrote an answer file there, which was deleted before Stage 3. Stage 3 continued in Stage 2's context and had to produce the answer again. In the same context the agent also had to identify and remove four distractor messages, which it did with `Filter_context` in 89% of attempts. Compared with the plain agent, the SpiderHunter agent thus solved the task in a context that contained irrelevant messages, under an instruction not to solve it yet, and with its answer removed midway. The deficit relative to the plain agent was concentrated in hard tasks (27.4% against 33.1% pass@1, 38.7% against 51.6% pass@4), which are the tasks that require the longest sequences of queries (Table 5.1) and therefore lose most from an interruption.

**The plain agent was not limited by its budget.** The plain agent used 17.4 of its 30 steps on average and exhausted the budget in 13% of attempts, almost all of them incorrect (1% of correct attempts used the full budget). The additional budget of the SpiderHunter agent therefore offered little that the plain agent lacked. Taken with the first observation, this suggests that the base model already performs the exploration it needs within a single task, and that an external memory is largely redundant within a task, since a context window of 32,768 tokens holds most of what the agent observes in an attempt. The benefit of a memory must then come from transfer across tasks. The database-disjoint split, chosen to prevent leakage, removes the most direct form of such transfer. The remaining transfer, from earlier test tasks, supplied most of the retrieved entries, which suggests that it added more irrelevant content than useful knowledge.

**Scope of the comparison.** The test-set evaluation used the first iteration of the agent. The second iteration addressed two of the problems above: the question is visible in Stage 1, and the distractor stage is replaced by a planning stage in which the answer cannot be written. It was not evaluated on the test split, and its success rate during training (47.1%, Section 4.4) is not comparable with test-set figures, so whether it closes the gap to the plain agent is not known. The longer system prompt and the six additional actions of the SpiderHunter agent may also cost accuracy, but this was not measured.

Taken together, these observations indicate that the scaffold of the first iteration added steps and interruptions without adding knowledge the model lacked. For a model that already explores a database competently within one attempt, the structure did not pay for itself. This is consistent with the observation that the increase in accuracy from about 5% for Qwen2.5-Coder (Table 2.2) to about 45% in this study is attributable to the base model (Section 4.1).

## 5.2 Why Reinforcement Learning Did Not Improve the Agent

Training changed the policy, but not its accuracy. In the first iteration the divergence from the base model rose from about 0.007 to 0.017 nats per token over the run without an upward trend in the rollout success rate (Table 4.4), and the test-set accuracy of the trained adapter was within 0.7 points of the base model. In the repeated-training experiment the adapter moved by a comparable amount, yet accuracy on the five training tasks themselves fell from 67.5% to 57.5% (Section 4.5). The second result is the more informative: it rules out insufficient transfer to unseen databases as the sole explanation, since the procedure did not improve the agent even on the tasks it was trained on.

**What changed in the policy.** A divergence of 0.005 to 0.026 nats per token, accumulated over responses of tens to hundreds of tokens, is large enough to change the agent's output, and Table 5.2 shows that it did. The change, however, concerned how much the agent wrote rather than what it did. Between round 1 and round 4 of the repeated-training experiment the mean length of the agent's reasoning text per step rose by 54% (from 236 to 363 characters), almost entirely on local169 and local170, whose reasoning text roughly doubled, while the median response length did not change. The mix of actions was unchanged: the agent ran about 10 to 11 SQL queries per Stage 3 attempt in both rounds and directed about 5% of its actions to memory and context tools in every round. The decline in accuracy therefore cannot be explained by memory actions displacing solving steps. Training lengthened a subset of responses without changing the agent's strategy for solving the task.

**Table 5.2.** Behaviour on the four trained tasks of the repeated-training experiment (32 rollouts per round; bq230, which was never trained, is excluded).

| | Round 1 | Round 4 |
|---|---|---|
| Correct rollouts | 19 | 15 |
| Mean reasoning text per step (characters) | 236 | 363 |
| Median response per step (characters) | 275 | 271 |
| SQL queries per rollout in Stage 3 | 10.4 | 10.8 |
| Memory and context actions (share of all actions) | 4.5% | 4.6% |
| Mean Stage 3 steps | 16.0 | 17.2 |
| Plans accepted | 30 | 25 |

**Size of the decline.** The fall from 19 to 15 correct rollouts out of 32 is about one standard deviation of the difference between two independent samples of this size, so it is consistent with sampling noise. The smaller shifts in Table 5.2 (longer Stage 3, fewer accepted plans) are of the same order. The experiment thus shows the absence of an improvement on the training tasks, not a harmful effect of training.

Four factors are likely to contribute to the absence of improvement.

**Credit assignment over long trajectories.** A rollout comprises up to 30, 5 and 20 steps in its three stages, each step a response of up to several thousand tokens, and receives a single terminal reward. The group-relative advantage is assigned to every trained step of the rollout alike. A correct rollout typically contains exploratory and erroneous steps, and an incorrect one typically contains correct steps; with eight rollouts per task, the advantage cannot distinguish them. GRPO has been effective where a response is a single, coherent derivation [CITE: DeepSeekMath; DeepSeek-R1], and the agentic setting departs from this considerably.

**Few informative tasks and few updates.** About 39% of the training tasks of the first iteration (106 of 269) and 51% of those of the second (18 of 35) provided no signal because all rollouts agreed. The first iteration consisted of 162 updates and 324 optimiser steps. Given the variance of the advantage estimates described above, this is a small amount of training signal for a 27-billion-parameter model, even with a low-rank adapter.

**Where the gradient was applied.** In the first iteration the trained steps were mostly memory actions and terminating responses (Section 4.3), so that even a well-estimated advantage was applied to steps with little influence on correctness. The second iteration corrected this, and in the repeated-training experiment all trained steps were selected under the redesigned scheme. That the result did not improve indicates that the selection of steps, although necessary, was not sufficient.

**Noise from the sampling–training mismatch.** Rollouts were sampled from an INT4 model and the gradients computed on an NF4 model. The median per-token discrepancy between the log-probabilities of the two models (0.043 nats) was larger than the median divergence that training produced from the base model (0.011 nats per token; Section 4.2). The two quantities are measured differently and are not strictly comparable, but the comparison indicates that the difference between the sampling and training models is of the same order as the changes training introduced. The probability ratios in the objective are recomputed on the training model (Section 3.3), which removes the systematic part of this mismatch from the clipping, but the rollouts themselves are drawn from a slightly different policy from the one being optimised.

Each of these factors is a known difficulty of reinforcement learning for LLM agents [CITE]. Their combination at the scale available here — eight rollouts per task, one or two GPUs per role, and a few hundred optimiser steps — is likely to be the main reason that training did not improve the agent.

## 5.3 The Role of Memory and Rule-Based Checks

**Memory.** The memory reward was designed to measure whether the agent stores what the task requires, by comparing its memories with the schema elements of the gold query. In both iterations this reward was associated with success across tasks but only weakly within tasks (Sections 4.3 and 4.4). Since GRPO uses only differences within a group, the across-task association contributes nothing to learning, and the within-task association is too weak to guide it. A reward of this kind measures how easy a task is, because easy tasks are those whose relevant tables the agent finds; it does not measure whether a particular memory was useful. A more direct measure would test whether a memory changed the outcome, for example by replaying the final stage with and without it, at a cost of additional rollouts.

The content of the memory also departed from the design. Iteration 1 asked for procedural knowledge that transfers across databases, but most stored entries were database-specific facts (Section 4.3). With the question withheld, the agent had no basis on which to decide which procedures would be needed, and recorded what it observed instead. Iteration 2 accepted this and asked for database-specific facts relevant to the question, which makes the memory consequential within a task (Section 3.7.1) but forgoes transfer across databases.

**Rule-based checks.** The plan validation and the result check were intended to constrain the policy with rules grounded in the schema and the data. In the second iteration a plan was accepted in 268 of 280 rollouts with a median of one planning step, and the result check led to a revision in only 6 rollouts (Section 4.4). The checks therefore seldom intervened. This has two readings. The agent may have produced valid plans and well-formed results without assistance, in which case the checks are a safeguard with little effect on accuracy; or the checks may be too permissive to catch the errors that actually occur. The checks test necessary conditions — that tables and columns exist, that filter values have been observed, that a result is non-empty and well-formed — whereas the errors that dominate on Spider 2.0 concern the meaning of the data and the computation (Section 2.3), which such rules cannot detect without access to the intended answer. Neither component was ablated, so their effect on accuracy is not known. The rule-based checks, as implemented here, are therefore best understood as a set of guards against a class of structural errors, not as a mechanism that improves reasoning.

## 5.4 Comparison with Leading Methods on Spider 2.0

The methods that currently lead the Spider 2.0-Lite leaderboard reach reported accuracies of roughly 65% to 76% [CITE: leaderboard] [VERIFY: entries and figures at the time of submission]. They differ from SpiderHunter in two respects. First, they use large proprietary or frontier models. Second, they invest computation at inference time rather than in training: none of the documented leading systems trains the agent with reinforcement learning or maintains a learned long-term memory [VERIFY].

ReFoRCE [CITE: Deng et al., arXiv 2502.00675] is a representative, published example. In its latest version it compresses the database description by merging tables whose names share a prefix or suffix, keeping the full schema of one representative table per group, and uses the model to link the question to relevant tables when the description remains too long. It samples several candidate queries, selects the answer by majority vote over their execution results, and corrects syntax errors, semantic errors and empty results by self-refinement. For examples on which the candidates do not agree, it explores the relevant columns with additional queries and generates again. With o3, the latest version reports 36.56% on Spider 2.0-Lite, against 24.86% for Spider-Agent with the same model; the first version reported 24.50% [CITE: ReFoRCE, arXiv 2502.00675, v1 and v5]. This is a comparison of the kind argued for in Section 5.5: the method and the baseline use the same model.

Where the leaderboard lists methods run with an open Qwen model, the accuracies are far lower and close to those measured in this thesis. AgenticData with Qwen3 reaches 44.5% on Spider 2.0-Lite and ReFoRCE with Qwen3 35.6% [CITE: leaderboard; Sun et al., arXiv 2508.05002] [VERIFY: Qwen3 model size, and the figures at the time of submission], against 45.4% for the unmodified Spider-Agent with Qwen3.8-27B on the test split of this study (Section 4.1). The figures are not directly comparable: the leaderboard scores all 547 Spider 2.0-Lite tasks, including those on Snowflake, whereas this study uses 71 tasks from BigQuery and SQLite databases, and the models differ. They therefore do not place SpiderHunter on a level with these methods. They do show that, with open models of this family, methods considerably more elaborate than the plain agent have so far reported accuracies in the same range, which is consistent with the conclusion of Section 5.1 that at this scale the accuracy is set mainly by the model and not by the structure built around it.

The results of this thesis are consistent with the emphasis of these methods. For each system in Table 4.1, pass@4 exceeds pass@1 by 17 to 18 points: with Qwen3.8-27B, the plain agent finds a correct answer in at least one of four attempts on 63.4% of the test tasks but in only 45.4% of individual attempts. The model is therefore often capable of producing the correct answer but does not do so reliably. Methods that sample several candidates and select among them by execution address this gap directly, without changing the model. GRPO also exploits the difference between successful and unsuccessful attempts, but it must turn that difference into a change of weights, which, as Section 5.2 shows, did not succeed at the scale studied. Selection at inference time is a more direct use of the same variance and is the more promising direction for an open model of this size (Section 5.7).

## 5.5 Implications for Evaluating Agents on Spider 2.0

The results have a methodological implication beyond the method studied. Accuracy on Spider 2.0 has risen substantially since the benchmark was introduced [CITE: leaderboard], and the base model accounts for most of the difference between the 5.3% reported for Qwen2.5-Coder and the 45.4% of the plain agent in this study. A method evaluated with a newer model than its baseline will therefore appear to improve accuracy even if it contributes nothing. Claims of improvement on Spider 2.0 should be supported by a comparison with the unmodified agent using the same model, number of attempts, sampling settings and grader, as in Table 4.1, and by paired statistics over tasks. With 71 tasks, the confidence interval of a paired difference spans about ±5.6 points (Section 4.7), so differences of a few points, which are typical of the gains reported for agent scaffolds, cannot be established on a split of this size.

A second implication concerns the split. Most tasks are decided by their difficulty rather than by the system: 21 of the 71 test tasks were solved by no system in any attempt and 11 by every system in every attempt (Section 4.1). Differences between systems are therefore determined by about half of the tasks, which further reduces the effective size of the evaluation.

## 5.6 Limitations

Section 4.7 lists the threats to the validity of the measurements themselves. This section states the limitations that bound what the study as a whole can conclude.

**Scope of the conclusions.**

- **One model.** All experiments use Qwen3.8-27B, quantised to 4 bits, with a rank-16 adapter. The conclusions may not hold for smaller models, for which the scaffold might supply guidance the model lacks, or for larger models and adapters.
- **One benchmark subset.** The evaluation covers 71 Spider 2.0-Lite tasks on BigQuery and SQLite databases. Snowflake tasks and Spider 2.0-Snow were excluded, and the full Spider 2.0 setting, with its broader workflows, was not studied. With 71 tasks, differences of a few points cannot be detected (Section 4.7), so the study can exclude large effects of the method but not small ones.
- **Database-disjoint evaluation only.** The split was chosen so that no test database occurs in training. This is the appropriate test of generalisation, but it is also the setting least favourable to long-term memory, whose most direct use is to retain knowledge of databases that recur (Section 5.1). The study does not show whether memory helps when the same databases are queried repeatedly.

**Design of the evaluated agent.**

- **Only the first iteration was evaluated on the test set.** The test-set comparison of Section 4.1 concerns the first iteration. The second iteration, which removes the problems identified in Sections 4.3 and 5.1, was assessed only through its training rollouts and the repeated-training experiment on training tasks.
- **The first iteration did not test its own design cleanly.** Its Stage 2 was intended for context control, but its action space was not restricted, and the agent solved the task there in most attempts (Section 4.3). The evaluated agent is therefore a test of the scaffold as implemented, not of the AgeMem curriculum as specified.
- **No ablation.** Staged rollouts, long-term memory, context tools, plan validation and result checks were evaluated together. The contribution of each component is unknown, and the explanations of Sections 5.1 and 5.3 rest on trajectory statistics, not on controlled comparisons.

**Training.**

- **Limited training and single runs.** The first iteration was trained for one pass over 269 tasks, the second on 35 tasks, and the repeated-training experiment on five tasks. Each was run once, so the variance across runs is unknown, and the repeated-training result rests on 40 rollouts per round.
- **Few configurations.** Two learning rates ($10^{-5}$ and $3 \times 10^{-5}$), one adapter rank, one group size ($K = 8$) and one set of reward weights were used. No hyperparameter search was possible, and a configuration under which training helps cannot be ruled out.
- **Sampling and training on different models.** Rollouts were sampled from an INT4 model at temperature 0.9 and gradients computed on an NF4 model, whereas test attempts were sampled at temperature 0.7. The discrepancy between the two quantised models was of the same order as the changes training produced (Section 5.2).
- **Compute.** The scale of the experiments was set by the available hardware: two 48 GB GPUs, one for sampling and one for training. Larger groups, longer training and full-precision training were not feasible, and steps with very long contexts were lost to memory limits in the second iteration.

**Reward and analysis.**

- **Reward design.** The task reward is binary and the memory reward is computed by pattern matching against the schema elements of the gold query, which omits short and keyword-like identifiers and, for tasks without a gold query, depends on the group's correct rollouts. The weights of the reward terms were set by design and not tuned.
- **Partly unrecomputed analyses.** Some figures of the analysis of the first iteration (Section 4.3) are taken from earlier analyses and are marked as such; they have not been recomputed from the saved data.

## 5.7 Future Work

**Selection among candidates at inference time.** The gap between pass@1 and pass@4 (Section 5.4) suggests that sampling several attempts and choosing among them by agreement of their execution results, as the leading methods do, could raise accuracy without any training. Applying such selection to both the plain agent and the SpiderHunter agent, with the same model, would show how much of the gap can be closed this way and whether the memory or the rule-based checks improve the selection.

**Ablations with the same model.** The most immediate step is to evaluate each component separately against the plain agent with the same model: the agent with the question visible in exploration but without memory, with memory but without stages, and with the plan validation and result checks added to the plain agent alone. This would identify whether any component helps, and would test the explanations of Section 5.1. The second iteration should also be evaluated on the test split without training.

**Finer credit assignment.** Long, multi-stage trajectories with a single terminal reward give a weak signal. Rewards for intermediate steps, for example from the execution of partial queries or from a learned process reward model [CITE], or advantages estimated per stage, could focus the gradient on the steps that matter. Training on the final stage alone, given a fixed exploration and plan, would also shorten the horizon considerably.

**Better use of each task.** Restricting training to tasks with mixed outcomes, sampling larger groups for them, and resampling tasks whose groups agree would increase the fraction of rollouts that carry a learning signal [CITE: DAPO]. Rejection-sampling fine-tuning on correct trajectories [CITE] is a cheaper alternative that would establish whether the model can learn from its own successful attempts at all.

**Consistent sampling and training models.** Sampling and training on the same quantised representation, or correcting the importance ratios for the difference between the two, would remove a source of noise that was of the same order as the changes training produced.

**Memory where transfer is possible.** Long-term memory is most likely to help when the same databases recur, as in an organisation that queries one data warehouse repeatedly. Evaluating memory in a setting where training and test tasks share databases, with leakage controlled by holding out questions rather than databases, would test this use directly. A memory reward based on whether a memory changes the outcome (Section 5.3) would be a further improvement.

**Stronger rule-based checks.** The checks could be extended from structure to semantics within the limits of what can be verified without the answer: type checks on filters and aggregations, consistency between the plan's grain and the result's keys, and checks that the computed quantities are within plausible ranges. Whether such checks improve accuracy should be measured by ablation.
