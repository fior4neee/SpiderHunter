# Setup Environment (do this once)
# python3.11 spider_agent_setup_lite.py
cd /home/lphan26/Documents/SpiderHunter/Spider2/methods/spider-agent-lite
python3.11 spider_agent_setup_lite.py

source spider2-agent-311/bin/activate
export OPENAI_API_KEY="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"

# Change these variables for future runs
MODEL="gpt-4o"
SUFFIX="test5"
EXPERIMENT_NAME="${MODEL}-${SUFFIX}"

# Run Agent (Change -i to specify index range, e.g. -i 0-10 or -i all)
python3.11 run.py --model $MODEL -s $SUFFIX -i 0-10 --overwriting
# Postprocess & Gather Submission Data
python get_spider2lite_submission_data.py --experiment_suffix $EXPERIMENT_NAME --results_folder_name ../../spider2-lite/evaluation_suite/$EXPERIMENT_NAME
# Run Evaluation Suite
python3.11 ../../spider2-lite/evaluation_suite/evaluate.py --mode exec_result --result_dir ../../spider2-lite/evaluation_suite/$EXPERIMENT_NAME --gold_dir ../../spider2-lite/evaluation_suite/gold


python3.11 run_agemem_training.py \
  --task_id bq051 \
  --model gpt-4o \
  --num_rollouts 2 \
  --initial_memory_store ./agemem_training_results/20260802_task_bq097_agemem_training_results/agemem_store_latest.json