#!/usr/in/env python3
import os
import re
import sys
import json
import argparse
import logging
import copy
import math
import glob
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Any, Optional

import re uests

import pandas as pd
from tqdm import tqdm

# Ensure local imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spider_agent.agent.agents import AgeMemAgent
from spider_agent.training.pipeline import AgeMemPipeline
from spider_agent.training.distractor_gen import DistractorGenerator
from spider_agent.training.grpo import StepwiseGRPO, CompositeRewardCalculator
from spider_agent.training.grpo_trainer import GRPOTrainingClient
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


class PhaseManager:
    """Automates vLLM <-> local_server.py switching on a remote GPU via SSH.

    Rollout phase:  vLLM serves fast inference with logprobs.
    Training phase: local_server.py loads the model with QLoRA for GRPO updates.
    Both bind to the same port; only one runs at a time.
    """

    def __init__(self, ssh_host, ssh_port=22, model_path="Qwen/Qwen3.8-27B",
                 tp=2, max_model_len=16384, dtype="bfloat16", serve_port=8000,
                 local_server_path="/workspace/local_server.py",
                 health_url=None):
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port
        self.model_path = model_path
        self.tp = tp
        self.max_model_len = max_model_len
        self.dtype = dtype
        self.serve_port = serve_port
        self.local_server_path = local_server_path
        self.health_url = health_url or f"http://localhost:{serve_port}"
        self.current_phase = None

    def _ssh(self, cmd, timeout=30, fire_and_forget=False):
        full = ["ssh", "-p", str(self.ssh_port),
                "-o", "StrictHostKeyChecking=no",
                "-o", "ConnectTimeout=10",
                f"root@{self.ssh_host}", cmd]
        if fire_and_forget:
            proc = subprocess.Popen(
                full, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
            time.sleep(3)
            proc.terminate()
            return None
        return subprocess.run(full, capture_output=True, text=True, timeout=timeout)

    def _kill_gpu_processes(self):
        """Kill all GPU-holding processes and poll until GPUs are clear.
        Returns True if GPUs are clear (<500 MiB each), False if stuck."""
        self.current_phase = None
        kill_cmd = (
            "kill -9 $(ss -tlnp 2>/dev/null | grep ':{port} ' | grep -oP 'pid=\\d+' | grep -oP '\\d+') 2>/dev/null; "
            "pkill -9 -f 'vllm' 2>/dev/null; "
            "pkill -9 -f 'local_server' 2>/dev/null; "
            "pkill -9 -f 'ray::' 2>/dev/null; "
            "pkill -9 -f 'multiprocessing' 2>/dev/null; "
            "sleep 2; "
            "for PID in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do "
            "  PGID=$(ps -o pgid= -p $PID 2>/dev/null | tr -d ' '); "
            "  [ -n \"$PGID\" ] && kill -9 -$PGID 2>/dev/null; "
            "  kill -9 $PID 2>/dev/null; "
            "done; "
            "sleep 1; "
            "ls -la /proc/*/fd/* 2>/dev/null | grep /dev/nvidia | awk -F/ '{{print $3}}' | sort -u | xargs -r kill -9 2>/dev/null"
        ).format(port=self.serve_port)
        self._ssh(kill_cmd, timeout=60)

        max_attempts = 4
        for attempt in range(max_attempts):
            time.sleep(3 if attempt < 2 else 5)
            mem_values = self._gpu_mem_mib()
            if mem_values is None:
                logger.warning("PhaseManager: nvidia-smi failed, cannot verify GPU state.")
                continue
            if all(m <= 500 for m in mem_values):
                logger.info(f"PhaseManager: GPUs clear — {mem_values} MiB used.")
                return True
            logger.warning(
                f"PhaseManager: GPU memory still in use (attempt {attempt+1}/{max_attempts}): "
                f"{mem_values} MiB — killing remaining compute PIDs..."
            )
            self._ssh(
                "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null "
                "| xargs -r kill -9 2>/dev/null; "
                "ls -la /proc/*/fd/* 2>/dev/null | grep /dev/nvidia | awk -F/ '{print $3}' | sort -u | xargs -r kill -9 2>/dev/null",
                timeout=15,
            )

        logger.error(
            f"PhaseManager: GPUs NOT clear after all kill attempts (mem={mem_values} MiB). "
            "Likely need to restart the Vast.ai instance."
        )
        return False

    def _gpu_mem_mib(self):
        """Query per-GPU memory usage in MiB. Returns list of ints or None."""
        r = self._ssh(
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
            timeout=15,
        )
        if not r.stdout or r.returncode != 0:
            return None
        values = [
            int(x.strip())
            for x in r.stdout.strip().split("\n")
            if x.strip().isdigit()
        ]
        return values if values else None

    def _wait_ready(self, path="/health", timeout=600):
        url = f"{self.health_url}{path}"
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(url, timeout=5)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(5)
        return False

    def ensure_vllm(self):
        if self.current_phase == "vllm":
            try:
                r = requests.get(f"{self.health_url}/v1/models", timeout=5)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
        return self._start_vllm()

    def _start_vllm(self):
        logger.info("PhaseManager: killing all GPU processes and starting vLLM...")
        if not self._kill_gpu_processes():
            logger.error("PhaseManager: cannot start vLLM — GPUs still occupied.")
            return False
        cmd = (
            f"nohup vllm serve {self.model_path}"
            f" --tensor-parallel-size {self.tp}"
            f" --max-model-len {self.max_model_len}"
            f" --dtype {self.dtype}"
            f" --port {self.serve_port}"
            f" > /root/vllm.log 2>&1 < /dev/null &"
        )
        self._ssh(cmd, fire_and_forget=True)
        logger.info("PhaseManager: waiting for vLLM to become ready (up to 15 min)...")
        if self._wait_ready("/v1/models", timeout=900):
            self.current_phase = "vllm"
            logger.info("PhaseManager: vLLM is ready.")
            return True
        logger.error("PhaseManager: vLLM failed to start. Check /root/vllm.log on remote.")
        self.current_phase = None
        return False

    def switch_to_training(self):
        logger.info("PhaseManager: switching to training server...")
        if not self._kill_gpu_processes():
            logger.error("PhaseManager: cannot start training server — GPUs still occupied.")
            return False
        cmd = (
            f"nohup python3 {self.local_server_path}"
            f" --model_path {self.model_path}"
            f" --port {self.serve_port}"
            f" --checkpoint_dir /workspace/checkpoints"
            f" > /workspace/train.log 2>&1 < /dev/null &"
        )
        self._ssh(cmd)
        logger.info("PhaseManager: waiting for training server (up to 5 min)...")
        if self._wait_ready("/health", timeout=300):
            self.current_phase = "training"
            logger.info("PhaseManager: training server is ready.")
            return True
        logger.error("PhaseManager: training server failed. Check /workspace/train.log on remote.")
        self.current_phase = None
        return False

    def pull_checkpoints(self, local_dir="./checkpoints_vastai"):
        os.makedirs(local_dir, exist_ok=True)
        scp_cmd = [
            "scp", "-r",
            "-P", str(self.ssh_port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=10",
            f"root@{self.ssh_host}:/workspace/checkpoints/",
            local_dir,
        ]
        logger.info(f"PhaseManager: pulling checkpoints to {local_dir}...")
        try:
            result = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=120)
            if result.returncode == 0:
                logger.info(f"PhaseManager: checkpoints pulled to {local_dir}")
                return True
            else:
                logger.warning(f"PhaseManager: scp failed: {result.stderr.strip()}")
                return False
        except Exception as e:
            logger.warning(f"PhaseManager: checkpoint pull failed: {e}")
            return False


def _compare_pandas_table(pred: pd.DataFrame, gold: pd.DataFrame, condition_cols=None, ignore_order: bool = False) -> int:
    tolerance = 1e-2

    def normalize(value):
        if pd.isna(value):
            return 0
        return value

    def vectors_match(v1, v2, tol=tolerance, ignore_order_=False):
        v1 = [normalize(x) for x in v1]
        v2 = [normalize(x) for x in v2]
        if ignore_order_:
            v1 = sorted(v1, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
            v2 = sorted(v2, key=lambda x: (x is None, str(x), isinstance(x, (int, float))))
        if len(v1) != len(v2):
            return False
        for a, b in zip(v1, v2):
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(float(a), float(b), abs_tol=tol):
                    return False
            elif a != b:
                return False
        return True

    if condition_cols:
        if not isinstance(condition_cols, (list, tuple)):
            condition_cols = [condition_cols]
        gold_cols = gold.iloc[:, condition_cols]
    else:
        gold_cols = gold

    t_gold_list = gold_cols.transpose().values.tolist()
    t_pred_list = pred.transpose().values.tolist()
    for gold_vector in t_gold_list:
        if not any(vectors_match(gold_vector, pred_vector, ignore_order_=ignore_order) for pred_vector in t_pred_list):
            return 0
    return 1


def evaluate_rollout(instance_id: str, rollout_mnt_dir: str, gold_dir: str) -> Dict[str, Any]:
    """
    Compares the predicted result.csv from a rollout against gold CSV(s).
    exec_acc = 1 if every gold column vector is matched in the prediction, else 0.
    """
    eval_standard_path = os.path.join(gold_dir, "spider2lite_eval.jsonl")
    gold_exec_dir = os.path.join(gold_dir, "exec_result")

    # Load eval standard for this instance
    eval_standard = {}
    if os.path.exists(eval_standard_path):
        with open(eval_standard_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                if item["instance_id"] == instance_id:
                    eval_standard = item
                    break

    condition_cols = eval_standard.get("condition_cols")
    ignore_order = eval_standard.get("ignore_order", False)

    # Find predicted result CSV
    pred_csv = os.path.join(rollout_mnt_dir, "result.csv")
    if not os.path.exists(pred_csv):
        logger.warning(f"Eval [{instance_id}]: No result.csv found in {rollout_mnt_dir}")
        return {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": "no result.csv"}

    try:
        pred_df = pd.read_csv(pred_csv)
    except Exception as e:
        logger.warning(f"Eval [{instance_id}]: Failed to read result.csv: {e}")
        return {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": str(e)}

    # Find gold CSV(s): {instance_id}.csv or {instance_id}_a.csv, _b.csv, ...
    single_gold = os.path.join(gold_exec_dir, f"{instance_id}.csv")
    if os.path.exists(single_gold):
        gold_paths = [single_gold]
        is_multi = False
    else:
        gold_paths = sorted(glob.glob(os.path.join(gold_exec_dir, f"{instance_id}_*.csv")))
        is_multi = True

    if not gold_paths:
        logger.warning(f"Eval [{instance_id}]: No gold CSV found in {gold_exec_dir}")
        return {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": "no gold csv"}

    try:
        if not is_multi or len(gold_paths) == 1:
            gold_df = pd.read_csv(gold_paths[0])
            score = _compare_pandas_table(pred_df, gold_df, condition_cols, ignore_order)
        else:
            # Multiple gold variants — match against any one
            gold_dfs = [pd.read_csv(p) for p in gold_paths]
            multi_cond = condition_cols
            if multi_cond in (None, [], [[]], [None]):
                multi_cond = [[] for _ in range(len(gold_dfs))]
            elif len(gold_dfs) > 1 and not all(isinstance(s, list) for s in multi_cond):
                multi_cond = [multi_cond for _ in range(len(gold_dfs))]
            score = 0
            for i, gdf in enumerate(gold_dfs):
                cond = multi_cond[i] if i < len(multi_cond) else []
                if _compare_pandas_table(pred_df, gdf, cond, ignore_order):
                    score = 1
                    break
    except Exception as e:
        logger.warning(f"Eval [{instance_id}]: Comparison failed: {e}")
        return {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": str(e)}

    logger.info(f"Eval [{instance_id}]: exec_acc={score}")
    return {
        "success": score == 1,
        "exec_acc": float(score),
        "partial_acc": 0.0,
    }


def load_task_configs(dataset_path: str) -> List[Dict[str, Any]]:
    tasks = []
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
    return tasks


def _run_single_rollout(
    k: int,
    num_rollouts_K: int,
    task: Dict[str, Any],
    instance_id: str,
    source_data_dir: str,
    output_dir: str,
    model: str,
    s1_steps: int,
    s2_steps: int,
    s3_steps: int,
    initial_memory_store: Optional[str],
    memory_store_file: str,
    gold_dir: str,
    progress_callback=None,
) -> Dict[str, Any]:
    """Run one complete 3-stage AgeMem rollout. Thread-safe: each rollout gets
    its own agent, env, Docker container, and pipeline instance."""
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

    agent = AgeMemAgent(model=model, max_tokens=16384, temperature=0.7)

    has_loaded_memories = False
    if initial_memory_store and os.path.exists(initial_memory_store):
        loaded_cnt = agent.memory_store.load_memories_from_file(initial_memory_store)
        if loaded_cnt > 0:
            has_loaded_memories = True
    if os.path.exists(memory_store_file):
        loaded_cnt = agent.memory_store.load_memories_from_file(memory_store_file)
        if loaded_cnt > 0:
            has_loaded_memories = True

    def _on_progress(stage, step, total):
        if progress_callback:
            progress_callback(k, stage, step, total)

    pipeline = AgeMemPipeline(
        agent=agent,
        env=env,
        distractor_gen=DistractorGenerator(),
        max_stage1_steps=s1_steps,
        max_stage2_steps=s2_steps,
        max_stage3_steps=s3_steps,
        on_progress=_on_progress,
    )

    unified_trajectory = pipeline.run_unified_pipeline(
        rollout_task,
        preserve_initial_memory=has_loaded_memories
    )

    env.close()

    eval_result = evaluate_rollout(instance_id, rollout_mnt_dir, gold_dir)
    logger.info(f"Rollout {k} eval: exec_acc={eval_result['exec_acc']}, error={eval_result.get('error', 'none')}")

    rollout_logprobs = []
    for stage_key in ["tau_1", "tau_2", "tau_3"]:
        for step in unified_trajectory.get(stage_key, {}).get("trajectory", []):
            rollout_logprobs.append(step.get("logprob", -0.5))
    if not rollout_logprobs:
        rollout_logprobs = [-0.5]

    return {
        "k": k,
        "trajectory": unified_trajectory,
        "eval_result": eval_result,
        "logprobs": rollout_logprobs,
        "memories": agent.memory_store.get_all_memories(),
    }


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
    initial_memory_store: Optional[str] = None,
    gold_dir: Optional[str] = None,
    beta: float = 0.04,
    train: bool = False,
    learning_rate: float = 1e-6,
    clip_eps: float = 0.2,
    gradient_accumulation_steps: int = 16,
    max_seq_len: int = 4096,
    save_checkpoint_every: int = 1,
    parallel_rollouts: int = 1,
    phase_manager: Optional[PhaseManager] = None,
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
    grpo_engine = StepwiseGRPO(beta=beta)

    training_client = None
    if train:
        training_client = GRPOTrainingClient()
        logger.info(f"GRPO weight training ENABLED: lr={learning_rate}, beta={beta}, "
                     f"clip_eps={clip_eps}, grad_accum={gradient_accumulation_steps}")

    checkpoint_file = os.path.join(output_dir, "checkpoint_latest.json")
    memory_store_file = os.path.join(output_dir, "agemem_store_latest.json")
    final_model_policy_file = os.path.join(output_dir, "final_trained_model_policy.json")

    start_task_idx = 0
    training_stats = {
        "completed_tasks": [],
        "task_rewards": {},
        "global_step": 0
    }
    batch_data = []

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

    task_bar = tqdm(range(start_task_idx, len(tasks)), desc="Tasks", unit="task",
                    position=0, leave=True, dynamic_ncols=True)
    detail_bar = tqdm(total=1, desc="Starting...", position=1, leave=True,
                      bar_format="{desc}", dynamic_ncols=True)

    for task_idx in task_bar:
        task = tasks[task_idx]
        instance_id = task.get("instance_id", f"task_{task_idx}")
        task_bar.set_postfix_str(instance_id)
        logger.info(f"\n=======================================================")
        logger.info(f"Processing Task [{task_idx+1}/{len(tasks)}] ID [{instance_id}]: {task.get('question', '')[:60]}...")
        logger.info(f"=======================================================")

        group_trajectories = [None] * num_rollouts_K
        eval_results = [None] * num_rollouts_K
        old_log_probs = [None] * num_rollouts_K
        new_log_probs = [None] * num_rollouts_K
        all_accumulated_memories = []

        # Phase switch: ensure vLLM is running for rollouts
        if phase_manager:
            if not phase_manager.ensure_vllm():
                logger.error(f"Failed to start vLLM for task {instance_id}, skipping...")
                continue

        progress_lock = threading.Lock()
        def _progress_callback(k_idx, stage, step, total):
            with progress_lock:
                detail_bar.set_description_str(f"R{k_idx+1}/{num_rollouts_K} | {stage} {step+1}/{total}")

        max_workers = min(parallel_rollouts, num_rollouts_K)
        if max_workers > 1:
            logger.info(f"Running {num_rollouts_K} rollouts with {max_workers} parallel workers")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _run_single_rollout,
                    k, num_rollouts_K, task, instance_id,
                    source_data_dir, output_dir, model,
                    s1_steps, s2_steps, s3_steps,
                    initial_memory_store, memory_store_file, gold_dir,
                    _progress_callback,
                ): k
                for k in range(num_rollouts_K)
            }
            for future in as_completed(futures):
                k_idx = futures[future]
                try:
                    result = future.result()
                    k_done = result["k"]
                    group_trajectories[k_done] = result["trajectory"]
                    eval_results[k_done] = result["eval_result"]
                    old_log_probs[k_done] = result["logprobs"]
                    new_log_probs[k_done] = result["logprobs"]
                    all_accumulated_memories.extend(result["memories"])
                    logger.info(f"Rollout {k_done+1}/{num_rollouts_K} completed for {instance_id}")
                except Exception as e:
                    logger.error(f"Rollout {k_idx} failed for {instance_id}: {e}")
                    group_trajectories[k_idx] = {
                        "task_id": instance_id, "tau_1": {"trajectory": []},
                        "tau_2": {"trajectory": []}, "tau_3": {"trajectory": []},
                        "final_done": False, "final_result": "", "memories_count": 0,
                        "execution_time": 0.0,
                    }
                    eval_results[k_idx] = {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": str(e)}
                    old_log_probs[k_idx] = [-0.5]
                    new_log_probs[k_idx] = [-0.5]

        # Calculate Group Relative Advantages and Broadcast A_t = A_T
        processed_group = grpo_engine.compute_group_advantages(group_trajectories, eval_results)

        # Accumulate for batch-level J(θ) computation
        # ref_log_probs = old_log_probs (initial policy); when weight updates are
        # implemented, ref stays fixed while new_log_probs diverges after each update.
        batch_data.append({
            "instance_id": instance_id,
            "processed_group": processed_group,
            "old_log_probs": copy.deepcopy(old_log_probs),
            "new_log_probs": copy.deepcopy(new_log_probs),
            "ref_log_probs": copy.deepcopy(old_log_probs),
        })

        task_rewards = [r_k for r_k, _, _ in processed_group]
        task_advantages = [A_T for _, A_T, _ in processed_group]
        logger.info(f"Task [{instance_id}] rewards={[f'{r:.4f}' for r in task_rewards]}, advantages={[f'{a:.4f}' for a in task_advantages]}")

        # === GRPO Weight Training Phase ===
        train_result = None
        skip_training = False
        if training_client is not None:
            # Phase switch: kill vLLM, start local_server.py for training
            if phase_manager:
                if not phase_manager.switch_to_training():
                    logger.error(f"Failed to start training server for {instance_id}, skipping training this task...")
                    skip_training = True
            experience_buffer = []
            _bash_skip = re.compile(r'^Bash\(code=["\'](?:ls|cat|head|tail|grep|wc|echo|pwd|cd|find|file|du|df)\b', re.IGNORECASE)
            skipped_steps = 0
            for r_k, A_T, annotated_steps in processed_group:
                for step in annotated_steps:
                    action_str = step.get("action", "")
                    if _bash_skip.search(action_str):
                        skipped_steps += 1
                        continue
                    msgs = step.get("training_messages")
                    resp = step.get("training_response")
                    if msgs and resp:
                        experience_buffer.append({
                            "messages": msgs,
                            "response": resp,
                            "advantage": A_T,
                            "old_logprob": step.get("logprob", 0.0),
                        })
            if skipped_steps:
                logger.info(f"Filtered out {skipped_steps} exploratory Bash steps from training")

            if experience_buffer and not skip_training:
                exp_path = os.path.join(output_dir, f"{instance_id}_experience_buffer.json")
                with open(exp_path, "w", encoding="utf-8") as f:
                    json.dump(experience_buffer, f)
                logger.info(f"Saved experience buffer ({len(experience_buffer)} steps) to {exp_path}")

                logger.info(f"Sending {len(experience_buffer)} experience steps to server for GRPO update...")
                try:
                    train_result = training_client.train(
                        experience_buffer=experience_buffer,
                        beta=beta,
                        clip_eps=clip_eps,
                        learning_rate=learning_rate,
                        gradient_accumulation_steps=gradient_accumulation_steps,
                        max_seq_len=max_seq_len,
                    )
                    if train_result.get("error"):
                        logger.error(f"GRPO update returned error: {train_result['error']} — {train_result.get('message', '')}")
                    else:
                        logger.info(f"GRPO update result: loss={train_result.get('loss', 'N/A')}, "
                                    f"kl={train_result.get('mean_kl', 'N/A')}, "
                                    f"ratio={train_result.get('mean_ratio', 'N/A')}")
                except Exception as e:
                    logger.error(f"GRPO training request failed: {e}")
                    train_result = {"error": str(e)}

                train_succeeded = train_result and not train_result.get("error")
                if train_succeeded:
                    step_name = f"step_{training_stats['global_step'] + 1}_{instance_id}"
                    try:
                        training_client.save_checkpoint(name=step_name)
                        training_client.save_checkpoint(name="latest")
                        logger.info(f"Server LoRA checkpoint saved: {step_name} + latest")
                    except Exception as e:
                        logger.warning(f"Failed to save server checkpoint: {e}")
                    if phase_manager:
                        phase_manager.pull_checkpoints()
            else:
                logger.warning(f"No training experience extracted for task {instance_id}")

        detail_bar.set_description_str(f"R{num_rollouts_K}/{num_rollouts_K} | done")

        # Save trajectory results to disk inside current run output directory
        out_path = os.path.join(output_dir, f"{instance_id}_agemem_grpo.json")
        summary_log = {
            "instance_id": instance_id,
            "question": task.get("question", ""),
            "num_rollouts_K": num_rollouts_K,
            "rollout_rewards": task_rewards,
            "rollout_advantages": task_advantages,
            "eval_results": eval_results,
            "group_trajectories": group_trajectories,
            "train_result": train_result,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_log, f, indent=2)

        # Update training statistics
        training_stats["completed_tasks"].append(instance_id)
        training_stats["task_rewards"][instance_id] = task_rewards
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

    detail_bar.close()
    task_bar.close()

    # Compute batch-level objective J(θ) across all tasks
    J_theta, batch_stats = grpo_engine.compute_batch_objective(batch_data)
    logger.info(f"\nBatch Objective J(θ) = {J_theta:.6f}, |E| = {batch_stats['E']}, mean D_KL = {batch_stats['mean_kl']:.6f}")

    # Save batch objective stats
    batch_obj_file = os.path.join(output_dir, "batch_objective.json")
    with open(batch_obj_file, "w", encoding="utf-8") as f:
        json.dump(batch_stats, f, indent=2)

    # Save final trained model policy descriptor ready for call_llm & evaluation
    final_policy_data = {
        "model": model,
        "timestamp": datetime.now().isoformat(),
        "total_tasks_processed": len(training_stats["completed_tasks"]),
        "J_theta": J_theta,
        "batch_stats": {
            "E": batch_stats.get("E", 0),
            "mean_kl": batch_stats.get("mean_kl", 0.0),
            "mean_rho_A": batch_stats.get("mean_rho_A", 0.0),
            "beta": batch_stats.get("beta", 0.0),
        },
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
    logger.info(f"Batch Objective J(θ) = {J_theta:.6f}")
    logger.info(f"Final Trained Model Policy Descriptor: {final_model_policy_file}")
    logger.info(f"Checkpoint saved to: {checkpoint_file}")
    logger.info(f"Persistent Memory Store saved to: {memory_store_file}")
    logger.info("=======================================================")


def main():
    parser = argparse.ArgumentParser(description="Run AgeMem Spider-Agent GRPO Training Pipeline")
    parser.add_argument("--dataset_path", type=str, default="../../spider2-lite/spider2-lite.jsonl", help="Path to task dataset jsonl")
    parser.add_argument("--full_training", action="store_true", help="Execute full training across ALL tasks in Spider 2.0-Lite with maximum step capacity")
    parser.add_argument("--task_id", type=str, default=None, help="Specific task instance ID to run")
    parser.add_argument("--sample", type=str, default=None, help="Stratified random sample by difficulty: easy,medium,hard counts (e.g. '4,3,3' = 4 easy + 3 medium + 3 hard)")
    parser.add_argument("--no_sf", action="store_true", default=False, help="Filter out all Snowflake tasks (instance_id containing 'sf')")
    parser.add_argument("--max_tasks", type=int, default=None, help="Maximum number of tasks to train on")
    parser.add_argument("--num_rollouts", type=int, default=3, help="Number of parallel rollouts K in GRPO group")
    parser.add_argument("--model", type=str, default="gpt-4o", help="Model name")
    parser.add_argument("--output_dir", type=str, default="./agemem_training_results", help="Root directory for saving training run folders")
    parser.add_argument("--max_stage1_steps", type=int, default=None, help="Max steps for Stage 1 (LTM Construction). Defaults to max (30) if omitted.")
    parser.add_argument("--max_stage2_steps", type=int, default=None, help="Max steps for Stage 2 (STM Control under Distractors). Defaults to max (30) if omitted.")
    parser.add_argument("--max_stage3_steps", type=int, default=None, help="Max steps for Stage 3 (Task Execution). Defaults to max (30) if omitted.")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest saved checkpoint")
    parser.add_argument("--initial_memory_store", type=str, default=None, help="Path to initial LTM memory store snapshot (e.g. agemem_store_latest.json from a previous task run)")
    parser.add_argument("--gold_dir", type=str, default="../../spider2-lite/evaluation_suite/gold", help="Path to gold evaluation directory containing spider2lite_eval.jsonl and exec_result/")
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient β in J(θ) = (1/|E|) Σ [ρ·A − β·D_KL]")
    parser.add_argument("--home_local", action="store_true", default=False, help="Route model through home PC via Cloudflare tunnel (spiderhunter.stream). Without this flag, non-API models are routed to vast.ai GPU.")
    parser.add_argument("--train", action="store_true", default=False, help="Enable real GRPO weight training via server /v1/train endpoint")
    parser.add_argument("--learning_rate", type=float, default=1e-6, help="Learning rate for GRPO LoRA weight updates")
    parser.add_argument("--clip_eps", type=float, default=0.2, help="PPO-style clipping epsilon for importance ratio")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16, help="Gradient accumulation steps before optimizer.step()")
    parser.add_argument("--max_seq_len", type=int, default=16384, help="Max sequence length for training forward pass")
    parser.add_argument("--save_checkpoint_every", type=int, default=1, help="Save server LoRA checkpoint every N tasks")
    parser.add_argument("--parallel_rollouts", type=int, default=1, help="Number of rollouts to run concurrently via vLLM continuous batching (e.g. 2 for 2x RTX 5090 TP=2). Independent of GPU count — all GPUs serve one vLLM instance, this controls concurrent HTTP clients.")
    parser.add_argument("--ssh_host", type=str, default=None, help="SSH host for remote GPU instance (enables automatic vLLM <-> training server phase switching)")
    parser.add_argument("--ssh_port", type=int, default=22, help="SSH port for remote GPU instance")
    parser.add_argument("--tp", type=int, default=2, help="Tensor parallel size for vLLM on remote GPU")
    parser.add_argument("--max_model_len", type=int, default=16384, help="Max model context length for vLLM")
    parser.add_argument("--vllm_dtype", type=str, default="bfloat16", help="Data type for vLLM serving (bfloat16, float16, auto)")
    parser.add_argument("--remote_model_path", type=str, default=None, help="Model path on the remote GPU (defaults to --model with prefix stripped)")

    args = parser.parse_args()

    API_PREFIXES = ("gpt", "o1", "claude", "azure", "mixtral", "deepseek",
                    "codellama", "mistralai", "gemini")
    if args.home_local:
        os.environ.setdefault("LOCAL_API_BASE", "https://spiderhunter.stream")
        os.environ.setdefault("LOCAL_TRAIN_BASE", "https://spiderhunter.stream")
        if not args.model.startswith("local/"):
            args.model = f"local/{args.model}"
    elif not args.model.startswith(API_PREFIXES) and not args.model.startswith(("local/", "vllm/")):
        if not args.model.startswith("local/"):
            args.model = f"local/{args.model}"

    # Load tasks from dataset
    tasks = load_task_configs(args.dataset_path)
    if not tasks:
        logger.error(f"No tasks loaded from {args.dataset_path}. Check that the file exists and contains valid JSONL.")
        sys.exit(1)

    if args.no_sf:
        before = len(tasks)
        tasks = [t for t in tasks if "sf" not in t.get("instance_id", "")]
        logger.info(f"--no_sf: filtered out {before - len(tasks)} Snowflake tasks ({len(tasks)} remaining)")

    if args.sample:
        import random
        counts = [int(x) for x in args.sample.split(",")]
        assert len(counts) == 3, "--sample requires exactly 3 values: easy,medium,hard (e.g. '4,3,3')"
        n_easy, n_med, n_hard = counts
        by_diff = {"easy": [], "medium": [], "hard": []}
        for t in tasks:
            d = t.get("difficulty")
            if d in by_diff:
                by_diff[d].append(t)
        sampled = []
        for label, n in [("easy", n_easy), ("medium", n_med), ("hard", n_hard)]:
            pool = by_diff[label]
            if n > len(pool):
                logger.warning(f"Requested {n} {label} tasks but only {len(pool)} available, using all")
                sampled.extend(pool)
            else:
                sampled.extend(random.sample(pool, n))
        random.shuffle(sampled)
        tasks = sampled
        logger.info(f"Sampled {len(tasks)} tasks by difficulty: {n_easy} easy, {n_med} medium, {n_hard} hard")
        logger.info(f"Task IDs: {[t['instance_id'] for t in tasks]}")
    elif args.task_id:
        task_ids = [tid.strip() for tid in args.task_id.split(",")]
        tasks = [t for t in tasks if t.get("instance_id") in task_ids]

    if args.max_tasks and args.max_tasks > 0:
        tasks = tasks[:args.max_tasks]

    # Construct timestamped run subfolder inside root output_dir
    # e.g., agemem_training_results/20260727_full_agemem_training_results
    root_output_dir = args.output_dir
    date_str = datetime.now().strftime("%Y%m%d_%H%M")
    
    if args.full_training:
        setting_tag = "full"
    elif args.sample:
        setting_tag = f"sample_{args.sample.replace(',', '_')}"
    elif args.task_id:
        setting_tag = f"task_{args.task_id.replace(',', '_')}"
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

    # Create PhaseManager for automatic vLLM <-> training server switching
    phase_manager = None
    if args.ssh_host:
        remote_model = args.remote_model_path
        if not remote_model:
            remote_model = args.model.replace("vllm/", "").replace("local/", "")
        phase_manager = PhaseManager(
            ssh_host=args.ssh_host,
            ssh_port=args.ssh_port,
            model_path=remote_model,
            tp=args.tp,
            max_model_len=args.max_model_len,
            dtype=args.vllm_dtype,
        )
        logger.info(f"PhaseManager enabled: {args.ssh_host}:{args.ssh_port}, model={remote_model}, tp={args.tp}")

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
        initial_memory_store=args.initial_memory_store,
        gold_dir=os.path.abspath(args.gold_dir),
        beta=args.beta,
        train=args.train,
        learning_rate=args.learning_rate,
        clip_eps=args.clip_eps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_seq_len=args.max_seq_len,
        save_checkpoint_every=args.save_checkpoint_every,
        parallel_rollouts=args.parallel_rollouts,
        phase_manager=phase_manager,
    )


if __name__ == "__main__":
    main()
