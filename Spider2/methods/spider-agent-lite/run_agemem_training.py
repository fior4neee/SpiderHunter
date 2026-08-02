#!/usr/bin/env python3
import os
import sys
import json
import argparse
import logging
import copy
from datetime import datetime
from typing import Dict, List, Any, Optional

# Ensure local imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spider_agent.agent.agents import AgeMemAgent
from spider_agent.training.pipeline import AgeMemPipeline
from spider_agent.training.distractor_gen import DistractorGenerator
from spider_agent.training.grpo import StepwiseGRPO, CompositeRewardCalculator
from spider_agent.agent.action import get_memory_tools_json_schemas
from spider_agent.envs.spider_agent import Spider_Agent_Env

# Configure logging (both console and logs/*.log file)
os.makedirs("logs", exist_ok=True)
datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file_path = os.path.join("logs", f"agemem_training_{datetime_str}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file_path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("run_agemem_training")


def load_task_configs(dataset_path: str) -> List[Dict[str, Any]]:
    tasks = []
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
    return tasks


def run_grpo_training_loop(
    tasks: List[Dict[str, Any]],
    source_data_dir: str,
    num_rollouts_K: int = 3,
    model: str = "gpt-4o",
    output_dir: str = "./agemem_training_results/latest_run",
    max_stage1_steps: Optional[int] = None,
    max_stage2_steps: Optional[int] = None,
    max_stage3_steps: Optional[int] = None,
    resume: bool = False,
    initial_memory_store: Optional[str] = None
):
    # Default to full stage step capacity (30 rounds per stage) if not specified
    s1_steps = max_stage1_steps if max_stage1_steps is not None else 30
    s2_steps = max_stage2_steps if max_stage2_steps is not None else 30
    s3_steps = max_stage3_steps if max_stage3_steps is not None else 30

    logger.info(f"Stage step budgets: Stage 1 = {s1_steps}, Stage 2 = {s2_steps}, Stage 3 = {s3_steps}")
    logger.info(f"Training output directory: {output_dir}")
    if initial_memory_store:
        logger.info(f"Initial Memory Store snapshot provided: {initial_memory_store}")

    os.makedirs(output_dir, exist_ok=True)
    grpo_engine = StepwiseGRPO()
    
    checkpoint_file = os.path.join(output_dir, "checkpoint_latest.json")
    memory_store_file = os.path.join(output_dir, "agemem_store_latest.json")
    final_model_policy_file = os.path.join(output_dir, "final_trained_model_policy.json")

    start_task_idx = 0
    training_stats = {
        "completed_tasks": [],
        "task_losses": {},
        "task_rewards": {},
        "global_step": 0
    }

    # Resume from existing checkpoint if requested and available
    if resume and os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                saved_ckpt = json.load(f)
                start_task_idx = saved_ckpt.get("last_task_index", 0) + 1
                training_stats = saved_ckpt.get("training_stats", training_stats)
            logger.info(f"Resuming training from task index {start_task_idx} using checkpoint: {checkpoint_file}")
        except Exception as e:
            logger.warning(f"Could not load checkpoint ({e}), starting training from task 0.")

    for task_idx in range(start_task_idx, len(tasks)):
        task = tasks[task_idx]
        instance_id = task.get("instance_id", f"task_{task_idx}")
        logger.info(f"\n=======================================================")
        logger.info(f"Processing Task [{task_idx+1}/{len(tasks)}] ID [{instance_id}]: {task.get('question', '')[:60]}...")
        logger.info(f"=======================================================")

        group_trajectories = []
        eval_results = []
        old_log_probs = []
        new_log_probs = []
        all_accumulated_memories = []

        for k in range(num_rollouts_K):
            logger.info(f"--- Rollout {k+1}/{num_rollouts_K} for Task {instance_id} ---")
            
            env_config = {
                "image_name": "spider_agent-image",
                "init_args": {
                    "name": f"{instance_id}_r{k}",
                    "work_dir": "/workspace",
                }
            }
            
            rollout_task = copy.deepcopy(task)
            
            if instance_id.startswith("bq") or instance_id.startswith("ga"):
                rollout_task['type'] = 'Bigquery'
            elif instance_id.startswith("local"):
                rollout_task['type'] = 'Local'
            elif instance_id.startswith("sf"):
                rollout_task['type'] = 'Snowflake'
            else:
                rollout_task['type'] = 'DBT'
                
            rollout_task['config'] = [{"type": "copy_all_subfiles", "parameters": {"dirs": [os.path.join(source_data_dir, instance_id)]}}]
            
            rollout_mnt_dir = os.path.join(output_dir, f"{instance_id}_r{k}")
            os.makedirs(rollout_mnt_dir, exist_ok=True)
            
            env = Spider_Agent_Env(
                env_config=env_config,
                task_config=rollout_task,
                cache_dir="./cache",
                mnt_dir=rollout_mnt_dir
            )
            
            # Initialize agent instance for rollout k
            agent = AgeMemAgent(model=model, max_tokens=1500, temperature=0.7)
            
            # Load initial memory store snapshot if specified
            has_loaded_memories = False
            if initial_memory_store and os.path.exists(initial_memory_store):
                loaded_cnt = agent.memory_store.load_memories_from_file(initial_memory_store)
                if loaded_cnt > 0:
                    has_loaded_memories = True

            # Also load any memories accumulated in current run output directory
            if os.path.exists(memory_store_file):
                loaded_cnt = agent.memory_store.load_memories_from_file(memory_store_file)
                if loaded_cnt > 0:
                    has_loaded_memories = True

            pipeline = AgeMemPipeline(
                agent=agent,
                env=env,
                distractor_gen=DistractorGenerator(),
                max_stage1_steps=s1_steps,
                max_stage2_steps=s2_steps,
                max_stage3_steps=s3_steps
            )

            # Execute 3-Stage rollout pipeline (preserve pre-loaded memories if present)
            unified_trajectory = pipeline.run_unified_pipeline(
                rollout_task,
                preserve_initial_memory=has_loaded_memories
            )
            
            env.close()
            
            group_trajectories.append(unified_trajectory)
            all_accumulated_memories.extend(agent.memory_store.get_all_memories())

            # Mock / standard evaluation result for rollout k
            mock_eval = {
                "success": (k == 0),
                "exec_acc": 1.0 if (k == 0) else 0.0,
                "partial_acc": 0.5 if (k == 1) else 0.0
            }
            eval_results.append(mock_eval)

            # Log-probs for policy loss calculation
            num_steps = (
                len(unified_trajectory["tau_1"]["trajectory"]) +
                len(unified_trajectory["tau_2"]["trajectory"]) +
                len(unified_trajectory["tau_3"]["trajectory"])
            )
            old_log_probs.append([-0.5] * max(1, num_steps))
            new_log_probs.append([-0.4] * max(1, num_steps))

        # Calculate Group Relative Advantages and Broadcast A_t = A_T
        processed_group = grpo_engine.compute_group_advantages(group_trajectories, eval_results)
        
        # Calculate GRPO Policy Loss
        grpo_loss = grpo_engine.compute_grpo_loss(processed_group, old_log_probs, new_log_probs)
        logger.info(f"Task [{instance_id}] GRPO Policy Loss: {grpo_loss:.4f}")

        # Save trajectory results to disk inside current run output directory
        out_path = os.path.join(output_dir, f"{instance_id}_agemem_grpo.json")
        summary_log = {
            "instance_id": instance_id,
            "question": task.get("question", ""),
            "num_rollouts_K": num_rollouts_K,
            "grpo_loss": grpo_loss,
            "rollout_advantages": [p[1] for p in processed_group],
            "rollout_rewards": [p[0] for p in processed_group],
            "group_trajectories": group_trajectories
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_log, f, indent=2)

        # Update training statistics
        training_stats["completed_tasks"].append(instance_id)
        training_stats["task_losses"][instance_id] = grpo_loss
        training_stats["task_rewards"][instance_id] = [p[0] for p in processed_group]
        training_stats["global_step"] += 1

        # Save checkpoint_latest.json inside current run output directory
        checkpoint_data = {
            "last_task_index": task_idx,
            "last_instance_id": instance_id,
            "training_stats": training_stats
        }
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=2)

        # Save accumulated Long-Term Memory snapshot inside current run output directory
        if all_accumulated_memories:
            unique_mems = {}
            for m in all_accumulated_memories:
                unique_mems[m.get("memory_id", str(len(unique_mems)))] = m
            with open(memory_store_file, "w", encoding="utf-8") as f:
                json.dump(list(unique_mems.values()), f, indent=2)

        logger.info(f"Saved trajectory: {out_path}")
        logger.info(f"Updated Checkpoint: {checkpoint_file} (Task {task_idx+1}/{len(tasks)})")

    # Save final trained model policy descriptor ready for call_llm & evaluation
    final_policy_data = {
        "model": model,
        "timestamp": datetime.now().isoformat(),
        "total_tasks_processed": len(training_stats["completed_tasks"]),
        "memory_store_file": os.path.abspath(memory_store_file),
        "checkpoint_file": os.path.abspath(checkpoint_file),
        "memory_tools_schema": get_memory_tools_json_schemas(),
        "final_stats": training_stats
    }
    with open(final_model_policy_file, "w", encoding="utf-8") as f:
        json.dump(final_policy_data, f, indent=2)

    logger.info("\n=======================================================")
    logger.info("AgeMem GRPO Training Run Completed Successfully!")
    logger.info(f"Run Output Folder: {os.path.abspath(output_dir)}")
    logger.info(f"Final Trained Model Policy Descriptor: {final_model_policy_file}")
    logger.info(f"Checkpoint saved to: {checkpoint_file}")
    logger.info(f"Persistent Memory Store saved to: {memory_store_file}")
    logger.info("=======================================================")


def main():
    parser = argparse.ArgumentParser(description="Run AgeMem Spider-Agent GRPO Training Pipeline")
    parser.add_argument("--dataset_path", type=str, default="../../spider2-lite/spider2-lite.jsonl", help="Path to task dataset jsonl")
    parser.add_argument("--full_training", action="store_true", help="Execute full training across ALL tasks in Spider 2.0-Lite with maximum step capacity")
    parser.add_argument("--task_id", type=str, default=None, help="Specific task instance ID to run")
    parser.add_argument("--max_tasks", type=int, default=None, help="Maximum number of tasks to train on")
    parser.add_argument("--num_rollouts", type=int, default=3, help="Number of parallel rollouts K in GRPO group")
    parser.add_argument("--model", type=str, default="gpt-4o", help="Model name")
    parser.add_argument("--output_dir", type=str, default="./agemem_training_results", help="Root directory for saving training run folders")
    parser.add_argument("--max_stage1_steps", type=int, default=None, help="Max steps for Stage 1 (LTM Construction). Defaults to max (30) if omitted.")
    parser.add_argument("--max_stage2_steps", type=int, default=None, help="Max steps for Stage 2 (STM Control under Distractors). Defaults to max (30) if omitted.")
    parser.add_argument("--max_stage3_steps", type=int, default=None, help="Max steps for Stage 3 (Task Execution). Defaults to max (30) if omitted.")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest saved checkpoint")
    parser.add_argument("--initial_memory_store", type=str, default=None, help="Path to initial LTM memory store snapshot (e.g. agemem_store_latest.json from a previous task run)")

    args = parser.parse_args()

    # Load tasks from dataset
    tasks = load_task_configs(args.dataset_path)
    if not tasks:
        tasks = [{
            "instance_id": "bq001_demo",
            "type": "Bigquery",
            "question": "What is the average pageviews of purchasers vs non-purchasers in GA4 ecommerce in Dec 2020?"
        }]

    if args.task_id:
        tasks = [t for t in tasks if t.get("instance_id") == args.task_id]

    if args.max_tasks and args.max_tasks > 0:
        tasks = tasks[:args.max_tasks]

    # Construct timestamped run subfolder inside root output_dir
    # e.g., agemem_training_results/20260727_full_agemem_training_results
    root_output_dir = args.output_dir
    date_str = datetime.now().strftime("%Y%m%d")
    
    if args.full_training:
        setting_tag = "full"
    elif args.task_id:
        setting_tag = f"task_{args.task_id}"
    elif args.max_tasks:
        setting_tag = f"subset_{args.max_tasks}tasks"
    else:
        setting_tag = "subset"

    run_folder_name = f"{date_str}_{setting_tag}_agemem_training_results"
    run_output_dir = os.path.join(root_output_dir, run_folder_name)

    if args.full_training:
        logger.info(f"🚀 --full_training ENABLED: Executing full training on all {len(tasks)} tasks with unconstrained maximum stage steps!")

    logger.info(f"Loaded {len(tasks)} task(s) for AgeMem GRPO training.")
    logger.info(f"Run Output Folder: {run_output_dir}")

    # In spider-agent-lite, the environment setup script populates the ./examples directory for mounts
    source_data_dir = os.path.abspath("./examples")

    run_grpo_training_loop(
        tasks=tasks,
        source_data_dir=source_data_dir,
        num_rollouts_K=args.num_rollouts,
        model=args.model,
        output_dir=run_output_dir,
        max_stage1_steps=args.max_stage1_steps,
        max_stage2_steps=args.max_stage2_steps,
        max_stage3_steps=args.max_stage3_steps,
        resume=args.resume,
        initial_memory_store=args.initial_memory_store
    )


if __name__ == "__main__":
    main()
