# Thesis evidence archive

Copies of the 1,537 files that the thesis cites or takes its results from, saved on 29 November 2026.

**This archive is not a backup on its own.** It is on the same disk as most of the originals, and Git ignores it except for this file, `.gitignore` and `SHA256SUMS.txt`. Copy the whole folder to an external drive or private cloud storage.

## Contents

| Folder | What it is | Used in | Files | MB |
|---|---|---|---:|---:|
| `logs/iteration1_training/` | The 15 logs of the iteration 1 training run (162 updates) | 4.2, 4.3, Figures 3.3 and 4.1, Table 4.4 | 15 | 336.5 |
| `logs/iteration1_excluded_test_runs/` | The five 28 October test runs left out of Figure 4.1 | Figure 4.1 (exclusions) | 5 | 14.1 |
| `logs/iteration1_examples/` | `01_bq203.log`, the source of the screenshots | Appendix D.2 | 1 | 1.4 |
| `logs/evaluation_adapter_step268/` | Adapter evaluation, in two parts (43 + 28 tasks). This is the only record of the adapter's results | 4.1, Tables 4.1 to 4.3 | 2 | 38.5 |
| `logs/evaluation_base_model/` | Evaluation log of the untrained memory agent | 4.1 | 1 | 35.2 |
| `logs/evaluation_spider_agent/` | The four plain Spider-Agent runs (r0 to r3) | 4.1 | 4 | 14.4 |
| `logs/spider_agent_gpt4o_truncation/` | `normal-20260731@095354.log`, the truncated observation | Figure 3.1, Appendix D.1 | 1 | 0.5 |
| `logs/iteration2_training/` | The three logs of the iteration 2 training run | 4.4 | 3 | 26.7 |
| `logs/iteration2_intermediate_version/` | Intermediate version without the context reset (9 tasks, 72 rollouts) | 4.3 | 1 | 5.9 |
| `logs/repeated_training/` | Repeated training on five tasks | 4.5 | 1 | 13.1 |
| `results/evaluation_base_model/` | Result, reward and trajectory for every attempt (71 tasks × 4) | 4.1, 4.3 (memory coverage, Stage 3 as a replay), 5.1 | 336 | 862.1 |
| `results/evaluation_spider_agent/` | Trajectory and answer for every attempt (284), and `scores.json` | 4.1, 5.1 | 543 | 143.9 |
| `results/iteration2_training/` | 35 tasks (280 rollouts) and the trained steps. Includes `bq402_agemem_grpo.json` (the two plans), local286 and bq227 | 4.4, 5.3, Appendices D.3 to D.5 | 345 | 414.9 |
| `results/iteration2_intermediate_version/` | Results of the intermediate version | 4.3 | 82 | 85.4 |
| `results/repeated_training/` | Results for each task in rounds 1 to 4, and the trained steps | 4.5, 5.2 | 187 | 173.8 |
| `adapters/v1_step_268_bq397/` | Final iteration 1 adapter, the one evaluated on the test set | 4.1, 4.2 | 3 | 318.8 |
| `adapters/step_33_local283/` | Final iteration 2 adapter, and the starting point of the repeated training | 4.4, 4.5 | 3 | 318.8 |
| `adapters/step_15_local007_round3/` | Saved round 3 adapter from the repeated training | 4.5 | 3 | 318.8 |
| `analysis/memory_audit/` | Every `Add_memory` call extracted from the logs | 4.3 | 1 | 8.3 |

The code and the data split are not copied here. On 30 November 2026, I checked that these originals matched the copies that used to be here:

- **Code (in Git):** iteration 2 is in `Spider2/methods/spider-agent-lite/`, iteration 1 is the same folder at commit `9ba4f7c4`, and the trajectory viewer is `Spider2/front-end/app.html`. The iteration 2 files were checked against `main` on that date, so later changes may differ.
- **Data split (in Git):** `spider2-lite-train-bydb.jsonl` and `spider2-lite-test-bydb.jsonl` are in `Spider2/methods/spider-agent-lite/examples/`. The split was made with `split_dataset.py --split_by db` (train ratio 0.8, seed 42).
- **Difficulty token counts (only on the local disk):** `Spider2/spider2-lite/evaluation_suite/gold/spider2lite_eval.jsonl`. `Spider2/.gitignore` ignores `*.jsonl`, so **this file is not on GitHub**. Back it up with this archive.

Figures and screenshots are in `thesis/latex/figures/`. This includes `iter1_kl_verification.json`, the data for Figure 4.1.

## Checking the files

```bash
cd thesis/appendix && sha256sum -c SHA256SUMS.txt --quiet && echo OK
```

`SOURCES.json` lists where each file came from. For redacted files, it also gives the checksum of the original.

On 29 November 2026, these counts were reproduced from the archive: 129 (Spider-Agent) and 123 (memory agent, base model) correct out of 284; 121 correct for the adapter, from its logs; 132 of 280 for iteration 2; and 162 iteration 1 updates.

## Redacted files

In 21 files, an agent had printed `bigquery_credential.json`. In these copies, the private key and key ID are replaced with `REDACTED`. Nothing else was changed, and the JSON files still have the same structure. **The originals still contain the keys, so do not share them.**

- `logs/evaluation_adapter_step268/agemem_training_20261108_170515.log`
- `logs/evaluation_adapter_step268/agemem_training_20261109_141821.log`
- `logs/evaluation_base_model/agemem_training_20261109_215216.log`
- `logs/evaluation_spider_agent/normal-20261110@183501.log`
- `logs/evaluation_spider_agent/normal-20261110@183504.log`
- `logs/iteration1_training/agemem_training_20261029_013608.log`
- `logs/iteration1_training/agemem_training_20261030_153148.log`
- `logs/iteration1_training/agemem_training_20261102_130410.log`
- `logs/iteration1_training/agemem_training_20261104_000520.log`
- `logs/iteration1_training/agemem_training_20261104_122742.log`
- `logs/iteration2_intermediate_version/agemem_training_20261114_170759.log`
- `logs/iteration2_training/agemem_training_20261115_230437.log`
- `results/evaluation_base_model/20261109_2152_subset_agemem_training_results/bq090_agemem_grpo.json`
- `results/evaluation_base_model/20261109_2152_subset_agemem_training_results/bq111_agemem_grpo.json`
- `results/evaluation_base_model/20261109_2152_subset_agemem_training_results/bq442_agemem_grpo.json`
- `results/evaluation_spider_agent/qwen-27b-r0/bq111/spider/result.json`
- `results/evaluation_spider_agent/qwen-27b-r1/ga020/spider/result.json`
- `results/iteration2_intermediate_version/20261114_1707_subset_20tasks_agemem_training_results/ga032_agemem_grpo.json`
- `results/iteration2_intermediate_version/20261114_1707_subset_20tasks_agemem_training_results/ga032_experience_buffer.json`
- `results/iteration2_training/20261115_2304_subset_20tasks_agemem_training_results/bq230_agemem_grpo.json`
- `results/iteration2_training/20261115_2304_subset_20tasks_agemem_training_results/bq230_experience_buffer.json`

No credential files, `quickstart.sh` or `log.txt` files were copied. The database copies in the rollout folders and the agents' scratch files were also left out.

## Known gaps

- **Adapter evaluation:** the result files for each attempt were not kept. Only the logs remain. local018 has three graded attempts: rollout 0 failed with a Docker error (logged on 9 November at 09:00, about 6.5 hours after the task started) and counts as incorrect.
- **Iteration 1 training:** the result files for each rollout, including the 1,100 correct rollouts, and the saved training steps (experience buffers) were not kept. Only the logs remain.
- **Costs (Appendix A.6):** the Vast.ai billing export was in temporary storage and has been deleted. Download it again from Vast.ai, and save the BigQuery billing report too.
- **Error labels (section 3 of `thesis/DEFENCE_NOTES.md`, kept only on the local disk):** the CSV was in temporary storage and has been deleted. The labels for all 41 tasks are still in the table in that section.

## Adapters

The three `adapter_model.safetensors` files are hard links, so they take no extra disk space. Deleting the originals does not delete them, but **editing either one in place changes both**. Copying them to another drive creates ordinary files.
