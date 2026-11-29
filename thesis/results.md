# 4. Results

<!-- Draft. Every number was recomputed from the saved result files and run logs on 17 Nov 2026,
     except where marked [FROM NOTES]. [VERIFY] = confirm before submission. -->

This chapter reports five sets of results: the test-set comparison of the three systems (Section 4.1), the training dynamics of the first iteration (Section 4.2), the analysis of that iteration which motivated the redesign (Section 4.3), the behaviour of the second iteration during training (Section 4.4), and a repeated-training experiment on a fixed set of tasks (Section 4.5). Section 4.6 summarises the findings and Section 4.7 states the threats to validity.

## 4.1 Test-Set Comparison

Table 4.1 reports pass@1 and pass@4 on the 71 test tasks for the unmodified Spider-Agent, the iteration 1 memory agent with the base model, and the same agent with the adapter trained on all 269 training tasks.

**Table 4.1.** Test-set accuracy (pass@1 / pass@4, %). $K = 4$ attempts per task, temperature 0.7.

| System | All (71) | Easy (16) | Medium (24) | Hard (31) | BigQuery (44) | SQLite (27) |
|---|---|---|---|---|---|---|
| Spider-Agent | **45.4** / **63.4** | 59.4 / 68.8 | 52.1 / 75.0 | **33.1** / **51.6** | 40.9 / 56.8 | **52.8** / **74.1** |
| Memory agent, base model | 43.3 / 60.6 | 59.4 / 75.0 | **53.1** / **79.2** | 27.4 / 38.7 | 40.3 / 56.8 | 48.1 / 66.7 |
| Memory agent, trained adapter | 42.6 / 59.2 | 57.8 / 75.0 | 50.0 / 70.8 | 29.0 / 41.9 | **41.5** / 56.8 | 44.4 / 63.0 |

The three systems are within 2.8 points of one another on pass@1 and 4.2 points on pass@4. Table 4.2 gives the paired comparisons, computed over tasks on the per-task fraction of correct attempts.

**Table 4.2.** Paired differences in pass@1 (percentage points) over the 71 test tasks.

| Comparison | Mean difference | 95% CI | $t$ | Tasks better / worse / tied |
|---|---|---|---|---|
| Trained adapter − base model | −0.7 | [−6.3, 4.8] | −0.25 | 13 / 14 / 44 |
| Memory agent (base) − Spider-Agent | −2.1 | [−6.9, 2.6] | −0.88 | 7 / 14 / 50 |
| Memory agent (trained) − Spider-Agent | −2.8 | [−8.5, 2.9] | −0.98 | 12 / 17 / 42 |

None of the differences is statistically significant. Two observations follow.

**Training produced no measurable change.** The trained adapter and the base model differ by 0.7 points, with the adapter better on 13 tasks and worse on 14. The distribution of tasks by number of correct attempts is also similar (Table 4.3). Training did change the adapter. In LoRA the $B$ matrices are initialised to zero, so a new adapter leaves the model unchanged; in the final adapter (step 268) every value in all 256 $B$ matrices is non-zero. The divergence of the adapted policy from the base model, measured on the training model, also rose over the 162 updates, from a median of about 0.007 nats per token in the first quarter of the run to 0.017 in the last (Table 4.4). The evaluation logs record that this adapter was loaded and that all 14,231 generation requests of its evaluation were sent to it, whereas all 14,499 requests of the base-model evaluation were sent to the base model. The result is therefore that of an adapter that training had changed, and this change did not produce a measurable difference in accuracy.

**The memory scaffold did not improve the base model.** The memory agent is 2.1 points below Spider-Agent, although it uses more steps per attempt: on average 27.0, 12.9 and 10.8 steps in its three stages, against a budget of 30 steps for Spider-Agent. The deficit is concentrated in hard tasks (27.4% against 33.1% pass@1, and 38.7% against 51.6% pass@4).

**Table 4.3.** Number of test tasks by correct attempts out of four.

| Correct attempts | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Spider-Agent | 26 | 12 | 2 | 11 | 20 |
| Memory agent, base model | 28 | 8 | 10 | 5 | 20 |
| Memory agent, trained adapter | 29 | 8 | 6 | 11 | 17 |

Task difficulty, not the system, determines the outcome for most tasks: 21 of the 71 tasks were solved by no system in any of the twelve attempts, and 11 were solved in all twelve. The systems differ only on the remaining 39 tasks.

## 4.2 Training Dynamics of Iteration 1

The first iteration was trained for one pass over the 269 training tasks with eight rollouts per task (2,152 rollouts).

**Reward signal.** Of the 269 tasks, 163 (61%) had mixed outcomes and could contribute a gradient; 47 were solved by all eight rollouts and 59 by none. Updates were applied for 162 tasks, with 32 steps each: 5,184 trained steps and 324 optimiser steps in total. Overall, 1,100 of the 2,152 rollouts were correct (51.1%), and 78.1% of tasks were solved by at least one rollout. By difficulty, the rollout success rate was 62.9% (easy), 55.3% (medium) and 37.5% (hard).

**No trend in success rate.** Table 4.4 divides the run into quarters in training order. The divergence of the adapted policy from the base model grew steadily, from a median of 0.007 to 0.017 nats per token, while the rollout success rate showed no upward trend. Because each quarter contains different tasks, the success rates are not directly comparable, but the absence of a trend is consistent with the test-set result.

**Table 4.4.** Iteration 1 training run by quarter.

| Quarter | Tasks | Rollout success (%) | Updates | Median KL from base (nats/token) |
|---|---|---|---|---|
| 1 | 67 | 51.7 | 39 | 0.0066 |
| 2 | 67 | 50.9 | 41 | 0.0085 |
| 3 | 67 | 54.3 | 36 | 0.0136 |
| 4 | 68 | 47.6 | 46 | 0.0167 |

Over all updates the median divergence was 0.011 nats per token (interquartile range 0.005 to 0.023); ten updates reported values above 0.1. These do not reflect unusual updates: their probability ratios were in the same range as those of the other updates (mean ratio 0.998 to 1.000, maximum ratio 1.1 to 1.7, at most 0.11% of tokens clipped), and the next update returned to the usual range in each case, apart from a run of six consecutive updates early in training. The large values come from the estimator, which averages $\exp(\Delta) - \Delta - 1$ over tokens, with $\Delta$ the log-probability of a token under the base model minus that under the adapted policy; a few tokens whose probability fell sharply under the adapter can dominate this average. Since $\beta = 0$, the divergence was computed for monitoring only and did not enter the loss. The discrepancy between the log-probabilities of the sampling model and the training model had a median of 0.043 nats per token over the updates. For each response it is the absolute difference between the two summed log-probabilities divided by the number of tokens, and it is averaged over the trained steps of an update; token-level differences of opposite sign therefore cancel, and the value is not comparable with the divergence above. LoRA dropout was active when the adapted policy was evaluated but not for the base model, so the individual divergence values are approximate. Figure 4.x shows the divergence at every update together with the check run on the adapter after it; every check found a difference from the base model (`latex/figures/training_curve.png`). The size of this difference is not a reliable measure of how much training changed the model: the score of the base model was identical to four decimal places within each log, but the score of the same saved step differed by up to 0.084 when it was loaded again (14 reloads), compared with a median difference of 0.024 between the adapter and the base model. The check was also not run on an untrained adapter. The evidence that training changed the adapter is therefore its weights (Section 4.1), supported by the divergence, which was only about 0.00003 nats per token at the first update.

## 4.3 Analysis of Iteration 1

**Composition of the trained steps.** In 159 of the 162 updates the 32 trained steps consisted of 10 final steps and 22 memory or context actions, and no other step. In the 11 updates whose selected steps I inspected during the run, 72% of the final steps were the terminating action and about 19% were SQL queries, that is, about two query steps per task; these step buffers were not kept after the run. Applying the same selection rule to the rollouts of the base-model evaluation gives the same share of terminating actions, 72%. The policy gradient was therefore applied mainly to memory actions and to a fixed one-line response, and hardly to the steps in which the query is written.

**Content of the memory.** During training the agent issued 8,288 `Add_memory` calls, of which 5,380 were stored. Although Stage 1 asked for procedural knowledge, between 54% and 70% of the stored entries were database-specific schema or data facts. The share of calls that were stored fell from 78% to 52% over the run as the persistent bank grew and the duplicate check rejected more entries. In the base-model evaluation, 74.7% of the entries returned by retrieval in Stage 3 (867 of 1,161) originated from earlier tasks in the bank and not from the rollout's own Stage 1.

**Relation between memory quality and success.** The training logs do not record which of the parallel rollouts stored each memory, so this relation was measured on the base-model evaluation, where the reward breakdown of every attempt is saved. Coverage is the share of the gold query's schema elements that the memories stored by an attempt contain, as computed by the memory reward. On the 36 test tasks that have a gold query (107 attempts), correct attempts had higher coverage than incorrect ones (63% against 51%), and tasks with higher mean coverage were solved more often (correlation 0.30). Within the ten tasks with mixed outcomes, however, coverage was higher in the correct attempts in three tasks, lower in six and equal in one (mean difference −9 points; sign test p = 0.51). The association across tasks therefore reflects task difficulty and does not show that better memories cause success. Ten tasks are too few to rule out a small effect within tasks, but they give no evidence of one. A reward based on this coverage therefore rewards the ease of a task rather than the quality of its memories.

**Stage 3 as a replay.** In the first iteration the context was reset before Stage 2, but the question was visible in Stage 2 and its action space was not restricted (Section 3.5.1). In the base-model evaluation, the agent wrote an answer file during Stage 2 in 172 of 284 attempts (61%); the file was deleted, and Stage 3 continued in the same context. In these attempts Stage 3 took a median of 5 steps and ran 1.9 SQL queries on average, against a median of 15 steps and 7.9 queries in the 112 attempts without an answer from Stage 2. The final stage thus mostly reproduced an answer derived in the stage before it. The success rate was higher in the first group (50.0% against 33.0%), which is expected, since an agent that reaches an answer early is more likely to be working on an easier task.

The pattern was stronger in an intermediate version of the second iteration, with the question visible from Stage 1 and the plan stage in place but without clearing the context, which was run on nine training tasks (72 rollouts). In 56 of the 72 rollouts the agent had already written an answer file during Stage 1, and in 48 rollouts Stage 3 lasted four steps or fewer: the agent reproduced the answer it had already derived. When the context is retained, the steps that solve the task lie in the exploration stage, and the final stage contains little to learn from. These observations led to clearing the context and removing created files before Stage 3.

## 4.4 Iteration 2 During Training

The second iteration was trained on 35 tasks (280 rollouts). It was not evaluated on the test set.

**Success rate.** 132 of 280 rollouts were correct (47.1%), and 71.4% of tasks were solved by at least one rollout. By difficulty the success rate was 82.5% (5 easy tasks), 47.5% (20 medium) and 28.8% (10 hard). These figures are in the range of the first iteration's training run (51.1%) given the small number of tasks. Clearing the context before Stage 3 therefore did not reduce the success rate, although the answer now has to be derived from the plan and the stored memories alone.

**Behaviour.** A plan was accepted in 268 of 280 rollouts, with a median of one planning step. Stage 3 took 12.5 steps on average (median 12), against four or fewer in most rollouts before the context was cleared; it reached the 20-step budget in 47 rollouts. The agent still wrote an answer file during Stage 1 in 183 rollouts (65%), which was deleted. The result check led to a revision in 6 rollouts, and the reminder for a missing answer file was issued in 17.

**Composition of the trained steps.** Sixteen updates were applied; one further update failed because every step exceeded GPU memory. Of the 768 selected steps, 493 (64%) were Stage 3 solving steps, 133 plan steps, 78 memory steps and 64 exploration steps used to fill the budget on tasks with short Stage 3 trajectories. Of these, 35 steps were dropped for memory. Compared with the first iteration, in which query-writing steps were nearly absent from the trained set, the redesign places the gradient on the steps that derive the answer.

**Size of the updates.** The adapter changed, but much less than in the first iteration. The median divergence from the base model over the run was 0.0003 nats per token (maximum 0.010), more than an order of magnitude below the first iteration, and at most 0.05% of tokens were clipped in any update. This median includes the early updates, when the adapter had hardly changed; in the last update the divergence was 0.0075. The run comprised 86 optimiser steps. Any effect of these changes on behaviour is likely to be small, but it was not tested, because the base model was not run under the new rollout design. The rollouts were also collected while the adapter was changing, so the success rate above mainly reflects the rollout design rather than the effect of training.

**Memory reward and success.** The memory reward was slightly higher in successful rollouts (0.65 against 0.59 on average). Within the 17 tasks with mixed outcomes it was higher in the successful rollouts in 9 and lower in 5.

## 4.5 Repeated Training on a Fixed Task Set

Because the second iteration's training changed the adapter only slightly (Section 4.4), the effect of training was tested directly in a smaller experiment with settings chosen to produce a larger change. If the training procedure can improve the agent at all, the improvement should appear first on the tasks it is trained on, without any need for transfer to unseen databases.

**Setup.** Five training tasks were selected: local170, local169, local100, bq230 and local007. Starting from the final adapter of the second iteration, the agent was trained on these tasks for three rounds, each round consisting of eight rollouts per task followed by a GRPO update on that task. A fourth round sampled eight rollouts per task with the final adapter and applied no update. To isolate the effect of the weights, the memory bank was frozen and empty at the start of every rollout, so that no stored knowledge carried over between rounds. To encourage a larger change than in Section 4.4, the learning rate was tripled to $3 \times 10^{-5}$, and gradient accumulation was set to 4 throughout. Each update of 48 steps therefore consisted of 12 optimiser steps, against 3 in the updates of Section 4.4 that used an accumulation of 16. The eleven updates comprised 132 optimiser steps, against 86 in Section 4.4. All other settings were those of the second iteration. In each round the rollouts of a task are sampled before that round's update to the task, so round 4 is the only round that reflects all three rounds of training; the comparison is therefore between round 1 and round 4.

**Table 4.5.** Correct rollouts per task and round (out of 8). Rounds 1–3 were followed by a training update on each task with mixed outcomes; round 4 is evaluation only.

| Task | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---|---|---|---|
| bq230 | 8 | 8 | 8 | 8 |
| local007 | 4 | 5 | 3 | 3 |
| local100 | 3 | 1 | 1 | 0 |
| local169 | 6 | 8 | 7 | 6 |
| local170 | 6 | 5 | 5 | 6 |
| Total (of 40) | 27 (67.5%) | 27 (67.5%) | 24 (60.0%) | 23 (57.5%) |
| Mean Stage 3 steps | 14.3 | 14.5 | 15.2 | 16.2 |

**Size of the updates.** Eleven updates were applied: bq230 was solved by all rollouts in every round and was never trained, and local169 was not trained in round 2 for the same reason. No step was lost to memory limits, and at most 0.4% of tokens were clipped in any update. The adapter moved much further from the base model than in Section 4.4: the divergence was between 0.005 and 0.026 nats per token in nine of the eleven updates, and was higher in rounds 2 and 3 than in round 1, which is the same range as in the late updates of the first iteration (Table 4.4). Two updates reported larger values (0.42 and 0.13), comparable to the isolated outliers observed in the first iteration.

**Outcome.** Accuracy on the training tasks did not improve. The success rate fell from 67.5% in round 1 to 57.5% in round 4; no task improved, two declined and three were unchanged. The largest decline occurred on local100, which was trained in all three rounds and fell from 3 to 0 correct rollouts. Stage 3 trajectories also became longer. The decline is not statistically significant (two-proportion $z = -0.92$, $p = 0.36$, which overstates the evidence because rollouts of the same task are not independent), and the experiment involves five tasks and a single run. The result therefore does not show that training harms the agent, but it does show that it did not improve the agent even on the tasks it was trained on, although its divergence from the base model was in the same range as in the late updates of the first iteration.

**Consequence for further training.** A full training run of the second iteration, and a planned run restricted to the 163 training tasks with mixed outcomes, were conditional on this experiment showing improvement on the training tasks. Given its outcome, neither was carried out: an additional estimated 80 to 110 GPU-hours of training would not be expected to produce an improvement that the procedure fails to produce on five tasks seen three times.

## 4.6 Summary of Findings

1. On 71 held-out tasks, a three-stage memory agent built on the base model performs no better than the unmodified Spider-Agent (43.3% against 45.4% pass@1), while using more steps.
2. Training the first iteration on 269 tasks moved the policy measurably away from the base model but did not change its accuracy (42.6% against 43.3% pass@1; 95% CI of the difference [−6.3, 4.8]).
3. The first iteration applied the policy gradient mostly to memory actions and terminating responses and rarely to query-writing steps, and its final stage could repeat an answer derived earlier.
4. The second iteration removes these two properties without loss of success rate: the answer is derived in the final stage from stored memories and a validated plan, and 64% of trained steps are solving steps.
5. The second iteration's training run changed the adapter only slightly (a median divergence of 0.0003 nats per token, against 0.011 in the first iteration). When repeated training on five tasks, with a higher learning rate and more optimiser steps per update, brought the divergence into the range of the first iteration's late updates, accuracy on those same tasks did not improve (67.5% to 57.5%, not significant), so further training of this design was not pursued.
6. About 40% of training tasks yield no learning signal because all rollouts agree, and on the test set 32 of 71 tasks are decided by task difficulty irrespective of the system.

## 4.7 Threats to Validity

- **Statistical power.** With 71 tasks the 95% confidence interval of a paired difference is about ±5.6 points. Differences smaller than roughly 8 points could not be detected reliably, so a small effect of training in either direction cannot be excluded.
- **Single runs.** Each system was trained and evaluated once. Variance across training runs was not measured. The repeated-training experiment (Section 4.5) uses five tasks and eight rollouts per task and round, so a change of one or two correct rollouts per task is within sampling noise.
- **Unequal step budgets.** The memory agent uses up to three stage budgets per attempt, whereas Spider-Agent was limited to 30 steps. The comparison favours the memory agent in compute, which strengthens rather than weakens the finding that it does not outperform the baseline.
- **Command time limit during evaluation.** A limit of 200 seconds per command run by the agent applied throughout the evaluations of the plain agent and of the base model, but in the evaluation of the adapter only for its last 28 tasks: in the first 43, which were run before the limit was extended to rollouts running in parallel, commands had no time limit. The limit stopped a command 6 times in the plain-agent evaluation, 11 times in the base-model evaluation and 7 times in the last 28 tasks of the adapter evaluation. The difference gave the adapter's commands more time, not less.
- **Change of configuration in iteration 2.** Gradient accumulation was changed from 16 to 4 after 20 tasks, and steps with very long contexts were lost to memory limits on a 48 GB GPU.
- **Reward validity.** The memory reward is computed from the gold query's schema elements by pattern matching, which omits very short and keyword-like identifiers. Within tasks it did not predict success in the base-model evaluation (Section 4.3).
