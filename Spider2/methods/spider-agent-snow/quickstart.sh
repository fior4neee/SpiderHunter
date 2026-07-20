# Activate Virtual Environment (located in spider-agent-lite)
source ../spider-agent-lite/spider2-agent-311/bin/activate

# Setup Environment (do this once)
# python spider_agent_setup_snow.py

# API Key Configuration
export OPENAI_API_KEY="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"

# Run Agent (Change -i to specify index range, e.g. -i 0-10 or -i all)
python3.11 run.py --model gpt-4o-mini -s testsnow3 -i 0 --overwriting

# Postprocess & Gather Submission Data
python get_spider2snow_submission_data.py --experiment_suffix gpt-4o-mini-testsnow3 --results_folder_name ../../spider2-snow/evaluation_suite/gpt-4o-mini-testsnow3

# Run Evaluation Suite
python3.11 ../../spider2-snow/evaluation_suite/evaluate.py --mode exec_result --result_dir ../../spider2-snow/evaluation_suite/gpt-4o-mini-testsnow3 --gold_dir ../../spider2-snow/evaluation_suite/gold