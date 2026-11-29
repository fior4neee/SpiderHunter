# Defence notes

Plain-language explanations and prepared answers for likely examiner questions. Not part of the thesis text.

---

## 1. Two 4-bit versions of the model (Section 3.3)

### The short version

Sampling and training used two differently compressed copies of Qwen3.8-27B. They behave almost, but not exactly, the same. All systems were evaluated on the same copy, so this cannot explain the gap between Spider-Agent and the untrained memory agent. It could affect the trained adapter's result, and it may have added noise to training. Neither effect was measured.

### What the two representations are

The model is about 27 billion numbers (weights). At normal 16-bit precision the weights alone need about 54 GB, and each GPU has 48 GB, so the model does not fit. Every number is therefore compressed to 4 bits (about 14 GB).

Analogy: reducing a photo from millions of colours to 16. It looks almost the same, but detail is lost, and the result depends on *which* 16 colours you keep. The two methods keep different ones.

| | **AWQ** (sampling GPU, vLLM) | **NF4** (training GPU, QLoRA) |
|---|---|---|
| Checkpoint | `cyankiwi/Qwen3.8-27B-AWQ-INT4`, compressed in advance by someone else | `Qwen/Qwen3.8-27B` (original), compressed by bitsandbytes when the trainer loads it |
| How it chooses the 4-bit values | Runs sample text through the model, finds the weights that matter most, and protects them | Uses 16 fixed levels spread to match the usual distribution of weights; no data involved |
| Why it was used | vLLM generates text with it very fast | It is the format QLoRA training supports |

The two copies predict similar next words for the same text, but not identical ones. Measured: a median discrepancy of **0.043 nats per token** (Section 4.2). For each response, this is the absolute difference between the two total log-probabilities, divided by the number of tokens. Differences in opposite directions cancel out, so it does **not** mean that each token's probability differs by about 4%.

### How the training loop used them

- The **AWQ copy** generates the rollouts.
- The **NF4 copy** learns from those rollouts and trains the LoRA adapter (a small set of "notes" on top of the model).
- After each update the adapter is loaded back into the AWQ copy for the next task.

This gives two mismatches:

1. The trainer learns from rollouts produced by a near-twin, not by itself.
2. The adapter is trained against the NF4 weights but used on the AWQ weights.

Safeguard in place: the old-policy probabilities in the PPO/GRPO ratio are recomputed on the NF4 trainer, not taken from vLLM, so the clipping maths is internally consistent (`local_server.py`, baseline pass).

### Does it matter?

- **Spider-Agent (45.4%) against the untrained memory agent (43.3%): no.** Both used the same AWQ checkpoint, and neither used the adapter.
- **Untrained (43.3%) against trained memory agent (42.6%): possibly.** The adapter was trained against the NF4 weights but tested on the AWQ weights, so some of what it learned may not have carried over. This was not measured.
- **What you cannot claim:** what unquantised (16-bit) Qwen3.8-27B would score. Never measured; listed as a limitation (Section 5.6).
- **Training: possibly some noise.** The size of the mismatch relative to the changes from training is not known. **Do not compare 0.043 with the median KL of 0.011.** The first averages differences that can cancel out; KL is, for small differences, about half the mean squared difference. Section 5.2 lists the mismatch as a possible factor, separate from the three likely ones.

### Prepared answers

1. **"Why not use one model for both sampling and training?"**
   It doesn't fit. A 27B model at 16 bits needs about 54 GB for the weights alone, more than a 48 GB GPU. vLLM cannot train, and generating with the training library is far slower. Two quantised copies on two GPUs was the only workable setup with this hardware.

2. **"Does this invalidate your results?"**
   No, but it limits how I interpret the adapter's result. All three systems were tested on the same AWQ checkpoint, so the mismatch cannot explain the gap between Spider-Agent and the untrained memory agent. It may have affected how well the adapter's training carried over from NF4 to AWQ. I did not measure that, and the thesis says so (Sections 3.3 and 5.6).

3. **"Could this explain why training failed?"**
   It may have contributed, but I did not test it on its own, so I cannot say how much. The repeated-training experiment does not rule it out, because it used the same two versions. The thesis lists three likely factors: credit assignment over long trajectories, too few informative tasks and updates, and where the gradient was applied. The mismatch is a possible fourth.

4. **"Did you measure it?"**
   I measured a median discrepancy of 0.043 nats per token between the two models' log-probabilities (Section 4.2). That is not the same kind of measurement as KL, so I cannot say how the mismatch compares with the changes from training. I did not measure its effect on the result.

5. **"How would you fix it?"**
   Use the same quantisation for sampling and training; train at full precision on a larger GPU; or correct the importance ratios for the gap between the two models (Section 5.7).

Careful: saying this kind of mismatch is common in LLM reinforcement learning even without quantisation is broadly true, but have a citation ready before claiming it.

---

## 2. HarnessSQL (Yang et al., arXiv 2610.12274, October 2026)

### What it is

- **Authors:** mostly HKUST, with Microsoft Research, Tsinghua University and the University of Macau.
- **Models:** Qwen3-8B and Qwen3-14B, full fine-tuning on 8× H800 GPUs.
- **Recipe:** (1) SFT on 2,512 verified multi-turn trajectories, generated by a teacher model (Qwen3.6-27B) inside the same tool harness; (2) execution-reward RL with DAPO, binary reward at the end of the episode, no KL term.
- **Evaluation:** Spider 2.0-SQLite, i.e. **all 135 SQLite tasks of Spider 2.0-Lite** (by our labels 10 easy, 67 medium, 58 hard).
- **Results (Table 2 of the paper):**

| Stage | Qwen3-8B | Qwen3-14B |
|---|---|---|
| Base | 15.5% | 22.2% |
| RL only | 20.0% | – |
| SFT | 30.4% | 37.8% |
| SFT + RL | 45.2% | 54.8% |

### The caveats that matter

1. **Not database-disjoint.** Their training tasks are synthesised from the same 30 SQLite databases as the 135 test tasks (Appendix E). They audit the *questions* for leakage, but the model is trained on the test databases' schemas and data. Our evaluation uses databases never seen in training. Their gains therefore include learning those specific databases, which our setup excludes by design.
2. **135 tasks is not a small or cherry-picked set.** It is the full SQLite part of Spider 2.0-Lite, larger than our 27 SQLite test tasks. Do not argue that the number is loose because of the task count.
3. **Not on the official leaderboard** (as far as we know). Their results are self-reported in a preprint.
4. **Different scale and resources:** 8B/14B models starting from low accuracy, a 27B teacher, 8× H800 GPUs, full fine-tuning. Ours: a 27B model already at about 45%, two 48 GB GPUs, LoRA, 4-bit.

### How it relates to our finding

- **RL alone barely helped them either:** +4.5 points on Qwen3-8B (15.5 → 20.0). That is consistent with our result that GRPO alone did not improve the agent.
- **Their large gains came from SFT first, then RL.** RL after SFT added 14.8 points, more than three times RL alone.
- **Their reward is simple:** a binary execution reward only. Our composite reward added a memory term that tracked task ease rather than memory quality (Section 5.3).
- Their trained 14B model (54.8% on all 135 SQLite tasks) is in the same range as our *untrained* plain agent on our 27 SQLite test tasks (52.8% pass@1). Different task sets, so not directly comparable, but it fits the thesis's point that the base model sets most of the level.

### Prepared answers

1. **"HarnessSQL trained an agent on Spider 2.0 and it worked. Why didn't yours?"**
   Their RL-only result shows the same thing ours does: RL directly on the base model gives small gains (+4.5 points). Their large improvement comes from supervised fine-tuning on verified trajectories before RL, which this thesis did not do. Their evaluation also shares databases with training, which ours deliberately does not.

2. **"Why didn't you do SFT first?"**
   The thesis tests whether RL with memory and rule-based checks improves the agent. A supervised start is the natural next step, and Section 5.7 proposes it: iteration 1 alone produced 1,100 correct rollouts with a 27B model, the same size as HarnessSQL's teacher, so SFT data could come from the agent's own verified rollouts (rejection-sampling fine-tuning).

3. **"Is your reward the problem?"**
   Partly, possibly. HarnessSQL gets RL gains after SFT with only a binary execution reward. Section 5.7 suggests dropping our memory term, since its relation to success within a task was weak.

4. **"Why isn't HarnessSQL more central in your thesis?"**
   It appeared on 8 October 2026, after the experiments were completed. It is cited in Section 2.5 and discussed in Section 5.7.

Note: the iteration 1 rollout files are no longer on disk (only the logs survive), so the 1,100 correct rollouts would have to be regenerated to actually run that SFT.

---

## 3. Which errors a newer model fixes (Spider 2.0 error categories)

Analysis of 27 November 2026. It is not in the thesis.

### The short version

Moving from Qwen2.5-Coder (5.3% in the Spider 2.0 paper) to Qwen3.8-27B (45.4% plain-agent pass@1 on my test split) mainly removes the mechanical failures: syntax and dialect errors, broken agent loops, unusable output. It does not mainly fix erroneous data analysis. Data analysis and filter errors are what remain, and they become the largest share of the failures.

Caveat: there are no Qwen2.5 trajectories on these tasks, so the "before" side comes from the Spider 2.0 paper's chart (Figure 2.2), which breaks down the failures of strong models. Only the Qwen3.8 side is measured.

### How the plain agent's attempts ended

Data: the four plain Spider-Agent runs with Qwen3.8-27B on the 71 test tasks (`/data/eval_results/spider_agent_bydb`, 284 attempts: 129 correct, 155 failed).

| How the 155 failed attempts ended | Share |
|---|---|
| Terminated with a non-empty, wrong answer | 71% (110) |
| No answer: step limit reached or stopped | 25% (38; 17 tasks; 22 of them had "observation too long" messages or timeouts) |
| Terminated with an empty result | 4% (6) |
| Terminated right after an SQL error | 1% (1) |

- 40% of the *correct* attempts hit at least one SQL or dialect error along the way and still succeeded. Errors happen, but the model repairs them within the attempt.
- Of the wrong answers, 54 were on hard tasks, 35 medium and 21 easy.
- Tasks with an external document: 8.3% of attempts solved, against 53.0% on the others (Section 2.3).

### Labels for the wrong answers

I labelled 111 attempts with a non-empty wrong answer: the 110 above plus the one that ended after an SQL error. For each, I read the question, the gold result, the agent's final query and result, and the gold SQL where it exists. Each attempt has one label, its main cause.

| Spider 2.0 category | Qwen3.8-27B wrong answers | Spider 2.0 chart (strong model, all failures) |
|---|---|---|
| Erroneous data analysis | 41.4% (46 attempts, 19 tasks) | 35.5% |
| — Incorrect planning | 27.0% | 17.7% |
| — Incorrect data calculation | 10.8% | 7.5% |
| — Incorrect dialect function usage | 3.6% (all bq403: `APPROX_QUANTILES` for an exact median) | 10.3% |
| Condition filter error | 18.9% (21, 9 tasks) | 11.5% |
| Wrong schema linking | 18.0% (20, 8 tasks) | 27.6% |
| — Wrong table / wrong column | 9.0% / 9.0% | 10.1% / 16.6% |
| Misunderstanding external knowledge | 8.1% (9, 3 tasks) | 4.7% |
| Answer format (no chart category) | 9.9% (11, 6 tasks) | — |
| Unclear, likely data drift | 3.6% (4, 1 task) | — |
| Syntax error | about 0% (1 of 155 failures) | 7.4% |
| Join error | none labelled | 8.3% |
| Excessive prompt length | the no-answer failures above | 5.1% |

### What changes with the newer model

- **Mostly fixed:**
  - Syntax errors (7.4% → about 0%).
  - Dialect-function errors (10.3% → 3.6%).
  - Agent-protocol failures: only 1% of failures end without a usable result.
- **Reduced:** schema linking (27.6% → 18%), especially wrong columns.
- **Not fixed, and now the largest share:**
  - Incorrect planning (17.7% → 27%): retention cohorts in the GA/Firebase tasks (ga005, ga020, ga021, ga028), F1 overtake logic (local355, local356), and competing readings of a definition.
  - Condition filter errors (11.5% → 19%): a wrong ID prefix (bq090: 'LUCKY' instead of 'LUCK'), aggregates left in (bq326), periods not restricted (ga019).
- **Consistent with Section 5.4:** pass@4 exceeds pass@1 by 17–18 points, so the model can often find the answer but not reliably. That is a planning and analysis problem, not a syntax one.

### Answer-format failures

About 10% of the wrong answers are right in substance and lose on output form:
- bq328 and bq339 list every region or month, with the correct one first.
- bq115 returns the top 10 rows, with the correct country first.
- bq326/r2 lists the 64 countries instead of giving the count.
- bq162 and bq278 leave out a required column.

Spider 2.0's chart has no category for this.

### Possible gold-answer problems (not verified)

- **bq034:** the agent finds 462 stations within 50 km, against 445 in the gold. Every gold row is in the agent's answer and there are no duplicates, so the station table was probably updated after the gold was made.
- **bq376:** the gold lists neighbourhoods with zero stations, although the question asks only for neighbourhoods with at least one.

### Limits

- **One annotator (me), one label per attempt.** Many attempts mix errors.
- **No gold SQL for 45 of the 111 attempts.** Those labels rest on comparing results only.
- **"Join error" got no labels.** Some filter or calculation errors may really be join problems that the final query alone did not show.
- **Not like for like.** The chart covers all failures of a strong model on the full benchmark. My table covers the wrong answers of one model on 71 tasks, with repeat attempts of the same task (4 × 41 tasks).

### Prepared answers

1. **"Does a newer model just solve Spider 2.0?"**
   It removes the mechanical failures: syntax, dialect and agent-loop errors. What remains is mostly erroneous data analysis and filter errors. 71% of Qwen3.8's failures are confident wrong answers, which is why accuracy is still under half.

2. **"So what kind of method would help next?"**
   Something aimed at analysis and interpretation, not at SQL correctness, for example:
   - selecting among several candidates by execution (the pass@1–pass@4 gap);
   - clarifying ambiguous definitions;
   - checking that the output has the form the question asks for (about 10% of the wrong answers).

3. **"How reliable are these labels?"**
   Single annotator, one label per attempt; 45 attempts have only a gold result. Read the percentages as rough proportions, not exact figures. Some, like the near-disappearance of syntax errors, are clear regardless.

### Per-task labels

Runs r0–r3 are the four evaluation runs.

| Task | Difficulty | Ext. doc | Attempts and labels |
|---|---|---|---|
| bq034 | easy | no | Unclear (likely data drift) (r0, r1, r2, r3) |
| bq051 | hard | no | Condition filter error (r2, r3) |
| bq059 | medium | no | Wrong table (r3) |
| bq090 | easy | no | Condition filter error (r0, r1, r2, r3) |
| bq112 | hard | no | Condition filter error (r0, r1, r2, r3) |
| bq115 | easy | no | Answer format (r3) |
| bq162 | medium | no | Answer format (r0, r1) |
| bq169 | medium | no | Condition filter error (r0) |
| bq278 | medium | no | Answer format (r0, r2, r3) |
| bq326 | hard | no | Condition filter error (r0, r3); Answer format (r2) |
| bq327 | medium | no | Incorrect data calculation (r0, r2, r3) |
| bq328 | medium | no | Answer format (r0, r2, r3) |
| bq339 | medium | no | Answer format (r0) |
| bq376 | easy | no | Wrong table (r0, r1, r2, r3) |
| bq393 | hard | no | Incorrect data calculation (r0, r1, r2, r3) |
| bq399 | medium | no | Wrong table (r0) |
| bq403 | medium | no | Incorrect dialect function usage (r0, r1, r2, r3) |
| bq442 | easy | yes | Wrong column (r0, r1, r2, r3) |
| bq457 | hard | yes | Misunderstanding external knowledge (r0, r1, r2, r3) |
| ga005 | hard | yes | Incorrect planning (r0, r1, r2, r3) |
| ga019 | medium | no | Condition filter error (r0, r1, r2, r3) |
| ga020 | hard | yes | Incorrect planning (r0, r1, r2, r3) |
| ga021 | hard | yes | Incorrect planning (r0, r1, r2, r3) |
| ga022 | medium | yes | Incorrect planning (r0, r1) |
| ga028 | hard | yes | Incorrect planning (r0, r1, r3) |
| local002 | hard | no | Incorrect planning (r0) |
| local003 | hard | yes | Misunderstanding external knowledge (r0, r2, r3) |
| local004 | easy | no | Wrong column (r0, r1, r2, r3) |
| local015 | hard | no | Incorrect data calculation (r2) |
| local017 | medium | no | Incorrect planning (r3) |
| local040 | hard | no | Incorrect planning (r2) |
| local049 | medium | no | Wrong column (r2, r3) |
| local066 | hard | no | Incorrect data calculation (r0); Wrong table (r2); Condition filter error (r3) |
| local073 | hard | no | Condition filter error (r2) |
| local309 | hard | no | Incorrect data calculation (r0); Wrong table (r1, r2, r3) |
| local311 | hard | no | Incorrect planning (r1) |
| local335 | medium | no | Incorrect planning (r0, r3); Incorrect data calculation (r1, r2) |
| local336 | hard | yes | Misunderstanding external knowledge (r1, r3) |
| local354 | medium | no | Condition filter error (r0, r1); Incorrect planning (r2) |
| local355 | hard | no | Incorrect planning (r1, r2, r3) |
| local356 | hard | no | Incorrect planning (r0, r1, r3) |

---

## 4. Hypothesis: fine-tune first, then RL, then evaluate on the test set

This is a hypothesis, not a result. It was not run, because of the budget (Appendix A.6).

### The claim

Supervised fine-tuning on the agent's own correct rollouts (rejection-sampling fine-tuning), followed by GRPO, would probably have done better on the test split than GRPO alone did in either iteration.

### Why I think so

- **It is the recipe that works in related work.** SQL-Trail, TRUST-SQL and HarnessSQL all fine-tune on correct multi-turn trajectories before RL. TRUST-SQL's ablation on BIRD-dev with a 4B model: SFT only 46.2, RL only 59.9, SFT then RL 64.9. Without SFT, its RL learned to exploit the reward by retrieving every table at once.
- **My own data points the same way.**
  - pass@4 (63.4%) exceeds pass@1 (45.4%) by 18 points, so the model can often solve a task but does not do so reliably. Fine-tuning on its own successes targets exactly that gap.
  - About 40% of the iteration 1 training tasks gave GRPO no signal because all rollouts agreed. SFT also learns from the all-correct tasks.
- **GRPO alone did not move accuracy.** In the repeated-training experiment (Section 4.5), the adapter's KL from the base model reached the same range as in iteration 1's late updates, yet accuracy did not improve even on the tasks it was trained on.

### How I would run it

1. Collect rollouts on the training split with the iteration 2 design (planning stage, validated plan, context reset) from the base model, K = 8. This is inference only.
2. Keep only correct and distinct trajectories, and fine-tune on them (RFT, Yuan et al.).
3. Then run GRPO:
   - with the execution reward only, without the memory reward, which tracked task ease;
   - only on tasks the fine-tuned model solves sometimes but not always;
   - with iteration 2's role-based step selection.
4. Evaluate on the same 71 test tasks: plain agent, base SpiderHunter, SFT only, and SFT then RL.

The design is informative either way. If SFT helps, the result comes with a clean ablation. If it does not, the negative finding also covers the standard recipe.

### Caveats

- **Scale.** The RFT paper found no gain from rejection sampling for 33B and 65B models. Qwen3.8-27B is close to that range, so a large gain is not guaranteed.
- **Data no longer on disk.** The iteration 1 rollout files are gone (Section 2), so the correct trajectories would have to be regenerated.
- **A cheaper alternative needs no training at all.** Sampling several attempts and selecting by execution agreement (MBR-exec) or a learned verifier targets the same pass@1–pass@4 gap. That is where MARS-SQL got its largest single gain.

### Prepared answer

**"What would you do with more budget?"**
Fine-tune on the agent's own correct planning-stage trajectories, then apply GRPO with only the execution reward, on tasks with mixed outcomes. Then evaluate it against the three existing systems on the same test split.
The reasons are that the related systems that succeed all use SFT before RL, and that my pass@1–pass@4 gap shows the model already finds correct answers but inconsistently.

---

## 5. "Why do all this if the accuracy is lower?"

### Prepared answer

> "I wanted to know whether memory and RL improve an open model on enterprise text-to-SQL. With a fair control, I found no significant improvement. I then used the training logs to investigate why, and redesigned the pipeline around what I found. The redesign moved training onto the steps that solve the task, but that wasn't enough to improve accuracy. So my contributions are the system, the controlled evaluation, and the diagnosis."

### Behind the answer

Table 4.1 as correct attempts (pass@1):

| System | All (284) | BigQuery (176) | SQLite (108) |
|---|---|---|---|
| Spider-Agent | 129 | 72 | 57 |
| Memory agent, base model | 123 | 71 | 52 |
| Memory agent, trained adapter | 121 | 73 | 48 |

- **Effect of training:** compare the adapter with the untrained memory agent. The difference is 2 attempts out of 284, so there is no measurable effect. This does not prove that there is no effect at all.
- **Gap to Spider-Agent:** the 8 attempts come from SQLite (9 fewer) and BigQuery (1 more). The cause is not known.
- **Do not claim subgroup wins.** The adapter's leads on BigQuery and Hard are 1 to 2 attempts, which is noise.
- **Why the control matters:** 42.6% against the 5.3% reported for Qwen2.5-Coder would look like an 8× improvement. The models and task sets differ, and the plain-agent control shows that the method does not explain the gain.

### Limits to concede

- There are no ablations, each system was trained and evaluated once, and iteration 2 was not run on the test set.
- The four mechanisms are supported by the logs. They are not proven causes.

---

## 6. "How do you know the adapter changed?" (Sections 4.1 and 4.2)

### Prepared answer

> "I checked the saved weights. LoRA's B matrices start at zero, so a new adapter does not change the model. In the final iteration 1 adapter, every value in all 256 B matrices is non-zero. KL from the base model also rose during training. But there was no measurable improvement in test accuracy."

### Evidence

- **Weights (main evidence):** all 45,875,200 values in the 256 B matrices are non-zero. This proves that training changed the adapter's weights. It does not show how much the agent's behaviour changed, or that the agent improved.
- **KL (supporting evidence):** it was about 0.00003 nats per token at the first update. The median rose from 0.007 in the first quarter of training to 0.017 in the last. LoRA dropout was on for the adapter but not for the base model, so individual values are approximate.
- **Which model each test used:** in the evaluation logs, all 14,231 requests for the adapter name the step-268 adapter, and all 14,499 requests for the base model name the base model. This shows where the requests were sent. It does not independently prove that the server applied the adapter's weights correctly.

### How to read nats per token

KL is 0 when the two models give the same probabilities. For small values, √(2 × KL) gives the typical (root-mean-square) change in log-probability per token. A KL of 0.011 gives about 0.15, or a relative probability change of about 16%. That could move a 50% chance to about 58%, not 66%. A few tokens can account for most of the change, so do not say that every token changed by 16%.

### Do not rely on the adapter checks

- All 176 iteration 1 checks found a difference from the base model (median 0.024).
- When the same saved step was loaded again, its score changed by up to 0.084 (14 reloads, of which one gave the same score). The cause is not known.
- The check was never run on an untrained adapter. The size of the difference is therefore not reliable, and the checks do not prove that training changed the model.

### If asked whether the server really applied the adapter

> "The logs show that the adapter was loaded and that every request in its evaluation was sent to it. I did not test an untrained adapter as a control, so I cannot independently confirm how the server applied its weights. The saved weights do prove that training changed the adapter itself."
