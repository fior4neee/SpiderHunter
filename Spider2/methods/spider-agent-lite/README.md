# Spider-Agent-Lite

An Agent Method Baseline for Spider 2.0-Lite based on Docker environment, extended with Agentic Memory (AgeMem) & Step-wise GRPO Policy Optimization.

## 🚀 Quickstart

#### Run Spider-Agent(Lite)

1. **Install Docker**. Follow the instructions in the [Docker setup guide](https://docs.docker.com/engine/install/) to install Docker on your machine. 
2. **Install conda environment**.
```bash
git clone https://github.com/xlang-ai/Spider2.git
cd methods/spider-agent-lite

# Optional: Create a Conda environment for Spider 2.0
# conda create -n spider2 python=3.11
# conda activate spider2

# Install required dependencies
pip install -r requirements.txt
```
3. **Configure credential**: You must update `snowflake_credential.json` and `bigquery_credential.json`.

Bigquery: To sign up for a BigQuery account, please follow this [guideline](https://github.com/xlang-ai/Spider2/blob/main/assets/Bigquery_Guideline.md).

Snowflake: Follow this [guideline](https://github.com/xlang-ai/Spider2/blob/main/assets/Snowflake_Guideline.md) and fill out this [Snowflake form](https://docs.google.com/forms/d/e/1FAIpQLScbVIYcBkADVr-NcYm9fLMhlxR7zBAzg-jaew1VNRj6B8yD3Q/viewform?usp=sf_link), and we will send you an account sign-up email, which will allow you to access the Snowflake database.


4. **Spider 2.0-Lite Setup**
```bash
gdown 'https://drive.google.com/uc?id=1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG' -O ../../spider2-lite/resource/
rm -rf ../../spider2-lite/resource/databases/spider2-localdb
mkdir -p ../../spider2-lite/resource/databases/spider2-localdb
unzip ../../spider2-lite/resource/local_sqlite.zip -d ../../spider2-lite/resource/databases/spider2-localdb

python spider_agent_setup_lite.py
```

5. **Run agent**
```bash
export OPENAI_API_KEY=your_openai_api_key
python run.py --model gpt-4o -s test1
```

---

## 🧠 AgeMem Framework: Agentic Memory & Step-wise GRPO Training

The **AgeMem** framework equips `Spider-Agent` with dynamic Long-Term Memory ($M_t$), Short-Term Memory ($C_t$) context management, 6 specialized memory tools, a 3-stage rollout pipeline ($\tau^{(1)}, \tau^{(2)}, \tau^{(3)}$), and Step-wise Group Relative Policy Optimization (GRPO).

### 6 Specialized Memory Tools
* **`Add_memory(content: str, metadata: dict)`**: Insert schema/table knowledge into vector LTM ($M_t$).
* **`Update_memory(memory_id: str, content: str)`**: Update existing entry in $M_t$.
* **`Delete_memory(memory_id: str, confirmation: bool)`**: Remove entry from $M_t$.
* **`Retrieve_memory(query: str, top_k: int)`**: Vector similarity search in $M_t$.
* **`Summary_context(span: str)`**: Compress active dialogue context window ($C_t$).
* **`Filter_context(criteria: str)`**: Remove distractor noise from active prompt context ($C_t$).

---

### 🏋️ Running the AgeMem GRPO Training Loop

All training runs are consolidated inside a single root directory: **`./agemem_training_results`**.
Each training run creates a subfolder named after the **date and setting** (e.g. `20260727_full_agemem_training_results`).

#### 1. Full Dataset Training (Maximum Step Capacity)
To run full training across every example in Spider 2.0-Lite with unconstrained stage step capacity (defaults to 30 steps per stage):

```bash
export OPENAI_API_KEY=your_openai_api_key

# Train on all tasks in Spider 2.0-Lite with maximum unconstrained steps
python run_agemem_training.py \
  --full_training \
  --model gpt-4o \
  --num_rollouts 4
```

> **Result Directory Created**: `./agemem_training_results/20260727_full_agemem_training_results/`

#### 2. Subset / Custom Step Training
If you want to cap max steps per stage or train on a subset of tasks:

```bash
python run_agemem_training.py \
  --model gpt-4o \
  --num_rollouts 4 \
  --max_stage1_steps 5 \
  --max_stage2_steps 5 \
  --max_stage3_steps 15 \
  --max_tasks 10
```

> **Result Directory Created**: `./agemem_training_results/20260727_subset_10tasks_agemem_training_results/`

#### 3. Resuming Training & Checkpoints
If training is interrupted, resume from the last completed task checkpoint:

```bash
python run_agemem_training.py \
  --full_training \
  --resume
```

---

### 📦 Training Run Folder Contents

Each run subfolder (e.g., `./agemem_training_results/20260727_full_agemem_training_results/`) contains everything needed to call upon the trained agent via `call_llm` and run evaluation:

1. **`final_trained_model_policy.json`**: Master policy descriptor linking model config, training stats, tool schemas, and path to the trained memory store.
2. **`agemem_store_latest.json`**: Serializes all trained Long-Term Memory ($M_t$) vector store entries ready to be loaded during inference/evaluation.
3. **`checkpoint_latest.json`**: Cumulative training progress checkpoint (task index, loss curves, reward histories).
4. **`{instance_id}_agemem_grpo.json`**: Detailed trajectory logs for each task containing 3-stage rollouts ($\tau^{(1)}, \tau^{(2)}, \tau^{(3)}$), rewards, and advantage calculations ($A_t = A_T$).

Viewed run_agemem_training.py:245-265

To run training on just **1 specific test case** (e.g., `bq011`), use the `--task_id` flag:

```bash
python run_agemem_training.py --task_id bq011 --model gpt-4o --num_rollouts 4
```

Alternatively, if you want to run just the **very first task** in the dataset without knowing its ID, you can use `--max_tasks 1`:

```bash
python run_agemem_training.py --max_tasks 1 --model gpt-4o --num_rollouts 4
```

---

### 🧪 Verification Suite

Run the end-to-end unit test suite verifying vector memory operations, context control, distractor noise generation, 3-stage pipeline rollouts, penalty equation cases, and GRPO advantage broadcasting:

```bash
python test_agemem_verification.py
```

---

### Evaluation

#### Extract Results

Reorganize run results into a standard submission format, here we store the answer directly into the evaluation suite:

```bash
python get_spider2lite_submission_data.py --experiment_suffix <The name of this experiment> --results_folder_name <Standard Submission Folders>
python get_spider2lite_submission_data.py --experiment_suffix gpt-4o-test1 --results_folder_name ../../spider2-lite/evaluation_suite/gpt-4o-test1
```

#### Run Evaluation Scripts

You can run `evaluate.py` in the [evaluation suite](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite/evaluation_suite) folder of `spider2-lite` to get the evaluation results.

```bash
python evaluate.py --result_dir gpt-4o-test1 --mode exec_result
```


