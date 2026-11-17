# 4. Results

<!-- Draft. Every number was recomputed from the saved result files and run logs on 17 Nov 2026,
     except where marked [FROM NOTES]. [VERIFY] = confirm before submission. -->

This chapter reports four sets of results: the test-set comparison of the three systems (Section 4.1), the training dynamics of the first iteration (Section 4.2), the analysis of that iteration which motivated the redesign (Section 4.3), and the behaviour of the second iteration during training (Section 4.4). Section 4.5 summarises the findings and Section 4.6 states the threats to validity.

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

**Training produced no measurable change.** The trained adapter and the base model differ by 0.7 points, with the adapter better on 13 tasks and worse on 14. The distribution of tasks by number of correct attempts is also similar (Table 4.3).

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

Over all updates the median divergence was 0.011 nats per token (interquartile range 0.005 to 0.023); ten updates reported values above 0.1, which we attribute to numerically unstable individual steps [VERIFY]. The mean absolute discrepancy between the log-probabilities of the sampling model and the training model had a median of 0.043 nats per token.

## 4.3 Analysis of Iteration 1

**Composition of the trained steps.** In 159 of the 162 updates the 32 trained steps consisted of 10 final steps and 22 memory or context actions, and no other step. In a sample of 11 updates, 72% of the final steps were the terminating action and about 19% were SQL queries, that is, about two query steps per task [FROM NOTES]. The policy gradient was therefore applied mainly to memory actions and to a fixed one-line response, and hardly to the steps in which the query is written.

**Content of the memory.** During training the agent issued 8,288 `Add_memory` calls, of which 5,380 were stored. Although Stage 1 asked for procedural knowledge, between 54% and 70% of the stored entries were database-specific schema or data facts. The share of calls that were stored fell from 78% to 52% over the run as the persistent bank grew and the duplicate check rejected more entries. In the base-model evaluation, 75% of the entries returned by retrieval in Stage 3 originated from earlier tasks in the bank and not from the rollout's own Stage 1 [FROM NOTES].

**Relation between memory quality and success.** Across tasks, rollouts that succeeded had stored more of the gold query's schema elements than rollouts that failed (63% against 51% coverage). Within the ten tasks that had mixed outcomes and a gold query, however, coverage was higher in the successful rollouts in only three and lower in six [FROM NOTES]. The association across tasks therefore reflects task difficulty and does not show that better memories cause success.

**Stage 3 as a replay.** An intermediate version of the second iteration, with the question visible and the plan stage in place but without clearing the context, was run on nine tasks (72 rollouts). In 56 of the 72 rollouts the agent had already written an answer file during Stage 1, and in 48 rollouts Stage 3 lasted four steps or fewer: the agent reproduced the answer it had already derived. When the context is retained, the steps that solve the task lie in the exploration stage, and the final stage contains little to learn from. This observation led to clearing the context and removing created files before Stage 3.

## 4.4 Iteration 2 During Training

The second iteration was trained on 35 tasks (280 rollouts). It was not evaluated on the test set.

**Success rate.** 132 of 280 rollouts were correct (47.1%), and 71.4% of tasks were solved by at least one rollout. By difficulty the success rate was 82.5% (5 easy tasks), 47.5% (20 medium) and 28.8% (10 hard). These figures are in the range of the first iteration's training run (51.1%) given the small number of tasks. Clearing the context before Stage 3 therefore did not reduce the success rate, although the answer now has to be derived from the plan and the stored memories alone.

**Behaviour.** A plan was accepted in 268 of 280 rollouts, with a median of one planning step. Stage 3 took 12.5 steps on average (median 12), against four or fewer in most rollouts before the context was cleared; it reached the 20-step budget in 47 rollouts. The agent still wrote an answer file during Stage 1 in 183 rollouts (65%), which was deleted. The result check led to a revision in 6 rollouts, and the reminder for a missing answer file was issued in 17.

**Composition of the trained steps.** Sixteen updates were applied; one further update failed because every step exceeded GPU memory. Of the 768 selected steps, 493 (64%) were Stage 3 solving steps, 133 plan steps, 78 memory steps and 64 exploration steps used to fill the budget on tasks with short Stage 3 trajectories. Of these, 35 steps were dropped for memory. Compared with the first iteration, in which query-writing steps were nearly absent from the trained set, the redesign places the gradient on the steps that derive the answer.

**Size of the updates.** The adapter remained close to the base model: the median divergence was 0.0003 nats per token (maximum 0.010), more than an order of magnitude below the first iteration, and at most 0.05% of tokens were clipped in any update. The run comprised 86 optimiser steps. With an adapter this close to the base model, no change in behaviour is expected, and the success rate above should be read as that of the base model under the new rollout design.

**Memory reward and success.** The memory reward was slightly higher in successful rollouts (0.65 against 0.59 on average). Within the 17 tasks with mixed outcomes it was higher in the successful rollouts in 9 and lower in 5.

## 4.5 Summary of Findings

1. On 71 held-out tasks, a three-stage memory agent built on the base model performs no better than the unmodified Spider-Agent (43.3% against 45.4% pass@1), while using more steps.
2. Training the first iteration on 269 tasks moved the policy measurably away from the base model but did not change its accuracy (42.6% against 43.3% pass@1; 95% CI of the difference [−6.3, 4.8]).
3. The first iteration applied the policy gradient mostly to memory actions and terminating responses and rarely to query-writing steps, and its final stage could repeat an answer derived earlier.
4. The second iteration removes these two properties without loss of success rate: the answer is derived in the final stage from stored memories and a validated plan, and 64% of trained steps are solving steps.
5. The second iteration was trained too briefly to move the policy, so whether the corrected design benefits from training remains open.
6. About 40% of training tasks yield no learning signal because all rollouts agree, and on the test set 32 of 71 tasks are decided by task difficulty irrespective of the system.

## 4.6 Threats to Validity

- **Statistical power.** With 71 tasks the 95% confidence interval of a paired difference is about ±5.6 points. Differences smaller than roughly 8 points could not be detected reliably, so a small effect of training in either direction cannot be excluded.
- **Single runs.** Each system was trained and evaluated once. Variance across training runs was not measured.
- **Unequal step budgets.** The memory agent uses up to three stage budgets per attempt, whereas Spider-Agent was limited to 30 steps. The comparison favours the memory agent in compute, which strengthens rather than weakens the finding that it does not outperform the baseline.
- **Order effects of the memory bank.** The bank accumulates across tasks, so results depend on task order. At evaluation the bank started empty for both memory-agent systems [VERIFY: that both evaluations ran the tasks in the same order].
- **Quantisation mismatch.** Rollouts are sampled from an AWQ-quantised model and the adapter is trained on an NF4-quantised model. The measured discrepancy (0.02 to 0.04 nats per token) adds noise to the probability ratios.
- **Harness changes during evaluation.** A 200-second timeout for agent-run scripts was active for the last 28 tasks of the adapter evaluation only [FROM NOTES].
- **Change of configuration in iteration 2.** Gradient accumulation was changed from 16 to 4 after 20 tasks, and steps with very long contexts were lost to memory limits on a 48 GB GPU.
- **Reward validity.** The memory reward is computed from the gold query's schema elements by pattern matching, which omits very short and keyword-like identifiers. Its relation to task success within tasks is weak in both iterations.
