# Defence notes

Plain-language explanations and prepared answers for likely examiner questions. Not part of the thesis text.

---

## 1. Two 4-bit versions of the model (Section 3.3)

### The short version

Sampling and training used two differently compressed copies of Qwen3.8-27B. They behave almost, but not exactly, the same. This does **not** affect the test-set comparison, because every system was evaluated on the same copy. It probably added some noise to training.

### What the two representations are

The model is about 27 billion numbers (weights). At normal 16-bit precision the weights alone need about 54 GB, and each GPU has 48 GB, so the model does not fit. Every number is therefore compressed to 4 bits (about 14 GB).

Analogy: reducing a photo from millions of colours to 16. It looks almost the same, but detail is lost, and the result depends on *which* 16 colours you keep. The two methods keep different ones.

| | **AWQ** (sampling GPU, vLLM) | **NF4** (training GPU, QLoRA) |
|---|---|---|
| Checkpoint | `cyankiwi/Qwen3.8-27B-AWQ-INT4`, compressed in advance by someone else | `Qwen/Qwen3.8-27B` (original), compressed by bitsandbytes when the trainer loads it |
| How it chooses the 4-bit values | Runs sample text through the model, finds the weights that matter most, and protects them | Uses 16 fixed levels spread to match the usual distribution of weights; no data involved |
| Why it was used | vLLM generates text with it very fast | It is the format QLoRA training supports |

The two copies predict almost the same next word for the same text, but not exactly. On average, the probability each copy gives a token differs by about **4%**. Measured: median **0.043 nats per token** (Section 4.2; exp(0.043) ≈ 1.044).

### How the training loop used them

- The **AWQ copy** generates the rollouts.
- The **NF4 copy** learns from those rollouts and trains the LoRA adapter (a small set of "notes" on top of the model).
- After each update the adapter is loaded back into the AWQ copy for the next task.

This gives two small mismatches:

1. The trainer learns from rollouts produced by a near-twin, not by itself.
2. The adapter is trained against the NF4 weights but used on the AWQ weights.

Safeguard in place: the old-policy probabilities in the PPO/GRPO ratio are recomputed on the NF4 trainer, not taken from vLLM, so the clipping maths is internally consistent (`local_server.py`, baseline pass).

### Does it matter?

- **Test-set comparison: no.** Plain Spider-Agent (45.4%), SpiderHunter base (43.3%) and SpiderHunter trained (42.6%) all ran on the same AWQ server. Any accuracy lost to compression applies equally to all three.
- **What you cannot claim:** what unquantised (16-bit) Qwen3.8-27B would score. Never measured; listed as a limitation (Section 5.6).
- **Training: some noise.** Training moved the model by about 1% per token (median KL 0.011, Section 4.2), while the copies differ by about 4%. The copy-to-copy difference is as large as the change training was trying to make. This is one of the four factors in Section 5.2, not the main explanation.

### Prepared answers

1. **"Why not use one model for both sampling and training?"**
   It doesn't fit. A 27B model at 16 bits needs about 54 GB for the weights alone, more than a 48 GB GPU. vLLM cannot train, and generating with the training library is far slower. Two quantised copies on two GPUs was the only workable setup with this hardware.

2. **"Does this invalidate your results?"**
   No. All systems in the test-set comparison were evaluated on the same AWQ checkpoint, so the comparison is like for like.

3. **"Could this explain why training failed?"**
   It may have added noise, but it is unlikely to be the main cause. In the repeated-training experiment (Section 4.5) the adapter moved the model as far as in iteration 1 (KL 0.005 to 0.026), yet accuracy did not improve even on the five tasks it was trained on. That points to the learning signal itself (credit assignment over long trajectories, few informative tasks) more than to the mismatch. The mismatch was not tested in isolation, and the thesis says so.

4. **"Did you measure it?"**
   Yes. Median 0.043 nats per token between the sampling and training models, compared with a median KL of 0.011 produced by training (Section 4.2).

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
