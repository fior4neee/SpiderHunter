#!/usr/bin/env python3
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
from typing import Dict, List, Any, Optional, Tuple

import requests

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spider_agent.agent.agents import AgeMemAgent
from spider_agent.training.pipeline import AgeMemPipeline
from spider_agent.training.schema import load_task_schema
from spider_agent.training.distractor_gen import DistractorGenerator
from spider_agent.training.grpo import StepwiseGRPO, CompositeRewardCalculator
from spider_agent.training.grpo_trainer import GRPOTrainingClient
from spider_agent.agent.action import get_memory_tools_json_schemas
from spider_agent.agent.memory import Embedder

EMBEDDING_CACHE_NAME = "memory_embedding_cache_all-mpnet-base-v2.npz"
from spider_agent.envs.spider_agent import Spider_Agent_Env

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("run_agemem_training")
log_file_path = None


def start_log_file(log_dir: str = "logs") -> str:
    """Create this run's log file and send all logging to it as well as the console.
    Called once from main(), after the arguments are parsed: importing this module (the
    unit tests) or asking for --help writes no log file."""
    global log_file_path
    if log_file_path is None:
        os.makedirs(log_dir, exist_ok=True)
        log_file_path = os.path.join(
            log_dir, f"agemem_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        handler = logging.FileHandler(log_file_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logging.getLogger().addHandler(handler)
    return log_file_path


# ---------------------------------------------------------------------------
# Adapter key patching for vLLM multimodal wrapper
# ---------------------------------------------------------------------------

def patch_adapter_keys_for_vllm(src_dir: str, dst_dir: str) -> str:
    """Copy a PEFT adapter from *src_dir* to *dst_dir*, rewriting keys so
    ``base_model.model.model.layers.*`` becomes
    ``base_model.model.language_model.model.layers.*``.

    Returns *dst_dir* on success.
    """
    import shutil
    try:
        import safetensors.torch as st
    except ImportError:
        logger.warning("safetensors not installed on laptop; falling back to remote patching")
        return src_dir

    os.makedirs(dst_dir, exist_ok=True)
    weights_src = os.path.join(src_dir, "adapter_model.safetensors")
    config_src = os.path.join(src_dir, "adapter_config.json")

    if not os.path.exists(weights_src):
        logger.warning(f"No adapter_model.safetensors in {src_dir}")
        return src_dir

    tensors = st.load_file(weights_src)
    new_tensors = {}
    for key, value in tensors.items():
        new_key = key.replace(
            "base_model.model.model.", "base_model.model.language_model.model."
        )
        new_tensors[new_key] = value

    st.save_file(new_tensors, os.path.join(dst_dir, "adapter_model.safetensors"))
    if os.path.exists(config_src):
        shutil.copy2(config_src, os.path.join(dst_dir, "adapter_config.json"))
    logger.info(f"Patched adapter keys: {src_dir} -> {dst_dir} ({len(new_tensors)} tensors)")
    return dst_dir


# ---------------------------------------------------------------------------
# ServerManager — two persistent servers, never killed by the loop
# ---------------------------------------------------------------------------

MEMORY_TOOL_ACTIONS = (
    "Add_memory", "Update_memory", "Delete_memory", "Retrieve_memory",
    "Summary_context", "Filter_context",
)
_MEMORY_ACTION_RE = re.compile(r"^(?:%s)\b" % "|".join(MEMORY_TOOL_ACTIONS))


def slim_processed_group(processed_group):
    """(reward, advantage, steps) per rollout, with each step cut down to its
    advantage — all that compute_batch_objective reads."""
    return [
        (r_k, A_T, [{"advantage_A_t": s["advantage_A_t"]} for s in steps])
        for r_k, A_T, steps in processed_group
    ]


def all_rollouts_failed(eval_results) -> bool:
    """True when no rollout matched the gold answer (exec_acc < 1 for all)."""
    results = [e for e in eval_results if e is not None]
    return bool(results) and all(float(e.get("exec_acc", 0.0)) < 1.0 for e in results)


INHERITED_DONE_FILE = "inherited_done_tasks.json"
REMOTE_CHECKPOINT_DIR = "/workspace/checkpoints"


def done_tasks_in(run_dirs):
    """Task ids finished in these run folders: every <task>_agemem_grpo.json, plus the
    tasks each folder inherited from earlier runs (inherited_done_tasks.json)."""
    done = set()
    for d in run_dirs:
        done |= {f[: -len("_agemem_grpo.json")] for f in os.listdir(d)
                 if f.endswith("_agemem_grpo.json")}
        inherited = os.path.join(d, INHERITED_DONE_FILE)
        if os.path.exists(inherited):
            with open(inherited, encoding="utf-8") as f:
                done |= set(json.load(f))
    return done


def filter_done_tasks(tasks, run_dirs):
    """Drop tasks already finished in run_dirs (or in the runs they continued)."""
    done = done_tasks_in(run_dirs)
    return [t for t in tasks if t.get("instance_id") not in done]


def latest_adapter_in(run_dir):
    """Name of the newest adapter a run folder produced (highest step_N), read from
    the model_used field of its task results. A resume_ prefix is stripped."""
    best = None
    for f in os.listdir(run_dir):
        if not f.endswith("_agemem_grpo.json"):
            continue
        try:
            with open(os.path.join(run_dir, f), encoding="utf-8") as fh:
                used = json.load(fh).get("model_used") or ""
        except (OSError, ValueError):
            continue
        name = used.split("/", 1)[-1]
        if name.startswith("resume_"):
            name = name[len("resume_"):]
        m = re.match(r"^step_(\d+)_", name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), name)
    return best[1] if best else None


def expand_rounds(tasks, rounds: int = 1, eval_round: bool = False):
    """Repeat the task list for ``rounds`` training rounds, plus one untrained round at the
    end with ``eval_round``. Each copy carries ``_round`` (1-based) and ``_train``. With a
    single round and no evaluation round the list is returned unchanged."""
    rounds = max(1, int(rounds or 1))
    if rounds == 1 and not eval_round:
        return list(tasks)
    out = []
    total = rounds + (1 if eval_round else 0)
    for r in range(1, total + 1):
        for t in tasks:
            c = dict(t)
            c["_round"] = r
            c["_train"] = r <= rounds
            out.append(c)
    return out


def round_output_dir(output_dir: str, task) -> str:
    """Folder for one task's results: output_dir itself, or output_dir/round<r> when the
    task list was repeated (see expand_rounds), so rounds do not overwrite each other."""
    r = task.get("_round") if isinstance(task, dict) else None
    return os.path.join(output_dir, f"round{r}") if r else output_dir


def all_rollouts_correct(eval_results) -> bool:
    """True when every rollout matched the gold answer (exec_acc == 1 for all)."""
    results = [e for e in eval_results if e is not None]
    return (bool(results) and len(results) == len(eval_results)
            and all(float(e.get("exec_acc", 0.0)) >= 1.0 for e in results))


# Optional limit on the prompt length (in characters) of a training step, for a trainer
# GPU that runs out of memory on long sequences (~3 characters per token). Off by
# default: the trainer already truncates to --max_seq_len and skips a step that does
# not fit.
MAX_TRAIN_PROMPT_CHARS = None

_SCORED_MEMORY_RE = re.compile(r"^(?:Add_memory|Retrieve_memory)\b")
_UNTRAINED_RE = re.compile(r"^(?:Update_memory|Delete_memory|None)\b")


_BASH_CODE_RE = re.compile(r'^Bash\(code=(["\'])(.*)\1\)\s*$', re.DOTALL)
_BASH_LOOK_RE = re.compile(r'^(?:ls|cat|head|tail|grep|wc|echo|pwd|cd|find|file|du|df)\b', re.IGNORECASE)


def is_file_look_bash(action: str) -> bool:
    """True for a Bash step that only looks around (ls, cat, head, grep ...): these are
    not trained. A command that also runs something (`cd /workspace && python solve.py`)
    or writes a file (`cat a.csv > result.csv`) is real work and is kept."""
    action = str(action or "")
    if not action.startswith("Bash("):
        return False
    m = _BASH_CODE_RE.match(action.strip())
    code = m.group(2) if m else action[len("Bash("):]
    code = re.sub(r'^code=["\']?', "", code)
    if re.search(r'(?<![0-9&])>{1,2}\s*(?!/dev/null|&)\S', code):          # writes a file
        return False
    parts = [p.strip() for p in re.split(r'&&|\|\||;|\n|\|', code) if p.strip()]
    return bool(parts) and all(_BASH_LOOK_RE.match(p) for p in parts)


def classify_training_step(c: Dict[str, Any], last_tau3_idx: Optional[int]) -> Optional[str]:
    """Training class of one candidate step, or None if it is never trained.

      solve   Stage 3 steps that plan, query or write the answer (Submit_plan, SQL,
              scripts and file edits)
      plan    plan-stage steps (Submit_plan and the SQL run to confirm a plan)
      memory  Add_memory / Retrieve_memory steps that brought in gold terms
              (memory_score > 0), and only from rollouts with a positive advantage:
              a useful memory in a rollout that then failed is not pushed down
      other   remaining exploration SQL and context tools
      finish  the Terminate that ends Stage 3: a fixed one-line reply, so it is only
              trained when every other class has run out of steps

    Never trained: Add_memory / Retrieve_memory with no credit, Update_memory,
    Delete_memory, unparsed steps, and every Terminate except the one that ends Stage 3.
    """
    action = str(c.get("action", ""))
    stage = c.get("stage")
    if _UNTRAINED_RE.match(action):
        return None
    if action.startswith("Terminate"):
        return "finish" if stage == "tau_3" and c.get("step_idx") == last_tau3_idx else None
    if _SCORED_MEMORY_RE.match(action):
        if float(c.get("memory_score") or 0.0) > 0 and float(c.get("advantage") or 0.0) > 0:
            return "memory"
        return None
    if action.startswith(("Summary_context", "Filter_context")):
        return "other"
    if stage == "tau_3":
        return "solve"
    if stage == "tau_2":
        return "plan"
    return "other"


def select_training_steps(
    candidates: List[Dict[str, Any]],
    max_steps: int,
    solve_share: float = 0.6,
    plan_share: float = 0.2,
    seed: Any = 0,
    max_prompt_chars: Optional[int] = MAX_TRAIN_PROMPT_CHARS,
    split: Optional[Tuple[int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Choose the steps of one task to train on.

    Each candidate carries ``rollout``, ``stage``, ``step_idx``, ``action``,
    ``advantage`` and optionally ``memory_score`` and ``prompt_chars``. Steps are
    classified by classify_training_step; unclassified steps and steps whose prompt is
    longer than ``max_prompt_chars`` are dropped. If more than ``max_steps`` remain
    (0 or None = no cap), ``solve_share`` of the cap goes to solve steps,
    ``plan_share`` to plan steps and the rest to memory steps; unused quota flows to
    solve, plan, memory, then other. Within a class steps are taken round-robin across
    rollouts, so passing and failing rollouts both stay represented:
      solve   per rollout: from the latest step to the earliest
      plan    latest first (the accepted plan before the rejected ones)
      memory  highest memory_score first
      other   random
      finish  (the final Terminate) only fills slots no other class could use

    ``split`` = (stage 1, stage 2, stage 3) replaces the shares with step counts:
    memory steps, plan steps and solve steps. Whatever the three leave of the cap goes
    to ``other`` steps (exploration SQL, context tools) first. A class with fewer
    steps than its count passes the rest on in the usual order.
    Original order is preserved in the result.
    """
    import random
    rng = random.Random(str(seed))

    last_tau3: Dict[Any, int] = {}
    for c in candidates:
        if c.get("stage") == "tau_3":
            last_tau3[c.get("rollout")] = max(last_tau3.get(c.get("rollout"), -1), int(c.get("step_idx") or 0))

    classes: Dict[str, Dict[Any, List[int]]] = {"solve": {}, "plan": {}, "memory": {}, "other": {}, "finish": {}}
    for i, c in enumerate(candidates):
        cls = classify_training_step(c, last_tau3.get(c.get("rollout")))
        too_long = (max_prompt_chars and c.get("prompt_chars") is not None
                    and c["prompt_chars"] > max_prompt_chars)
        c["select_class"] = "too_long" if (cls and too_long) else (cls or "dropped")
        if cls and not too_long:
            classes[cls].setdefault(c.get("rollout"), []).append(i)

    kept = sorted(i for per in classes.values() for idxs in per.values() for i in idxs)
    if max_steps is None or max_steps <= 0 or len(kept) <= max_steps:
        return [candidates[i] for i in kept]

    for r, idxs in classes["solve"].items():
        idxs.sort(key=lambda i: candidates[i]["step_idx"], reverse=True)
    for r, idxs in classes["plan"].items():
        idxs.sort(key=lambda i: candidates[i]["step_idx"], reverse=True)
    for r, idxs in classes["memory"].items():
        idxs.sort(key=lambda i: -float(candidates[i].get("memory_score") or 0.0))
    for r in sorted(classes["other"], key=str):
        rng.shuffle(classes["other"][r])

    def round_robin(per_rollout: Dict[Any, List[int]], quota: int, taken: set) -> List[int]:
        picked = []
        queues = [[i for i in per_rollout[r] if i not in taken] for r in sorted(per_rollout, key=str)]
        while quota > 0 and any(queues):
            for q in queues:
                if q and quota > 0:
                    picked.append(q.pop(0))
                    quota -= 1
        return picked

    chosen: List[int] = []
    if split is not None:
        memory_quota, plan_quota, solve_quota = (max(0, int(x)) for x in split)
        chosen += round_robin(classes["solve"], min(solve_quota, max_steps), set(chosen))
        chosen += round_robin(classes["plan"], min(plan_quota, max_steps - len(chosen)), set(chosen))
        chosen += round_robin(classes["memory"], min(memory_quota, max_steps - len(chosen)), set(chosen))
        spare = max_steps - (memory_quota + plan_quota + solve_quota)
        if spare > 0:
            chosen += round_robin(classes["other"], min(spare, max_steps - len(chosen)), set(chosen))
    else:
        solve_quota = max(1, int(round(max_steps * solve_share)))
        plan_quota = int(round(max_steps * plan_share))
        chosen += round_robin(classes["solve"], solve_quota, set(chosen))
        chosen += round_robin(classes["plan"], plan_quota, set(chosen))
        chosen += round_robin(classes["memory"], max_steps - len(chosen), set(chosen))
    for cls in ("solve", "plan", "memory", "other", "finish"):
        if len(chosen) >= max_steps:
            break
        chosen += round_robin(classes[cls], max_steps - len(chosen), set(chosen))

    return [candidates[i] for i in sorted(chosen)]



class ServerManager:
    """Manages two long-lived servers on a remote GPU machine:
      - GPU 0, port 8000: vLLM inference with LoRA hot-loading
      - GPU 1, port 8001: persistent LoRA trainer

    Servers are started once and never killed during the loop. A separate
    stop() method kills only the recorded PIDs.
    """

    VLLM_PID_FILE = "/workspace/.vllm.pid"
    TRAINER_PID_FILE = "/workspace/.trainer.pid"

    DEFAULT_VLLM_MODEL = "RedHatAI/Qwen3.8-27B-INT4"
    DEFAULT_TRAINER_MODEL = "Qwen/Qwen3.8-27B"
    DEFAULT_SERVED_NAME = "qwen-27b"

    def __init__(
        self,
        ssh_host: str,
        ssh_port: int = 22,
        trainer_model_path: str = DEFAULT_TRAINER_MODEL,
        vllm_model_path: str = DEFAULT_VLLM_MODEL,
        served_model_name: str = DEFAULT_SERVED_NAME,
        max_model_len: int = 32768,
        vllm_port: int = 8000,
        trainer_port: int = 8001,
        local_server_path: str = "/workspace/local_server.py",
        vllm_health_url: str = "http://localhost:8000",
        trainer_health_url: str = "http://localhost:8001",
        startup_timeout: int = 900,
        resume_adapter: Optional[str] = None,
        keep_local_every: int = 10,
    ):
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port
        self.trainer_model_path = trainer_model_path
        self.vllm_model_path = vllm_model_path
        self.served_model_name = served_model_name
        self.max_model_len = max_model_len
        self.vllm_port = vllm_port
        self.trainer_port = trainer_port
        self.local_server_path = local_server_path
        self.vllm_health_url = vllm_health_url
        self.trainer_health_url = trainer_health_url
        self.startup_timeout = startup_timeout
        self.resume_adapter = resume_adapter
        # Local adapter retention: keep every Nth step plus the newest (0 = keep all).
        # Only adapters pulled by THIS run are ever pruned.
        self.keep_local_every = keep_local_every
        self._pulled_this_run: List[str] = []

    # -- SSH helpers --

    def _ssh(self, cmd: str, timeout: int = 30) -> Optional[subprocess.CompletedProcess]:
        full = [
            "ssh", "-p", str(self.ssh_port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=10",
            f"root@{self.ssh_host}",
            cmd,
        ]
        try:
            return subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            logger.warning(f"SSH command timed out ({timeout}s): {cmd[:80]}...")
            return None

    def _ssh_detached(self, cmd: str, pid_file: str, log_file: str):
        """Launch *cmd* fully detached via setsid, redirect all streams, write PID."""
        # setsid ensures a new session; all three streams go to log_file or /dev/null
        wrapper = (
            f"setsid nohup env {cmd} > {log_file} 2>&1 < /dev/null & "
            f"echo $! > {pid_file}"
        )
        result = self._ssh(wrapper, timeout=15)
        if result is None:
            logger.warning("SSH detached launch may have timed out (expected for background start)")
        return result

    # -- Health checks --

    def _wait_healthy(self, url: str, path: str, timeout: int) -> bool:
        full_url = f"{url}{path}"
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(full_url, timeout=5)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(5)
        return False

    def _is_healthy(self, url: str, path: str) -> bool:
        try:
            r = requests.get(f"{url}{path}", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    # -- Server lifecycle --

    def ensure_servers(self) -> bool:
        """Check both servers, start whichever is missing. Returns True if both healthy."""
        vllm_ok = self._is_healthy(self.vllm_health_url, "/v1/models")
        trainer_ok = self._is_healthy(self.trainer_health_url, "/health")

        if vllm_ok:
            logger.info("vLLM server already healthy")
        else:
            logger.info("Starting vLLM server on GPU 0...")
            if not self._start_vllm():
                return False

        self.trainer_was_running = trainer_ok
        if trainer_ok:
            logger.info("Trainer server already healthy")
            if not self.resume_adapter:
                logger.warning(
                    "The trainer was already running, so it keeps whatever adapter it holds "
                    "in memory while vLLM starts on the base model. For a fresh run, stop it "
                    "first (pkill -f local_server.py on the instance)."
                )
        else:
            logger.info("Starting trainer server on GPU 1...")
            if not self._start_trainer():
                return False

        return True

    def _start_vllm(self) -> bool:
        cmd = (
            f"CUDA_VISIBLE_DEVICES=0 "
            f"VLLM_ALLOW_RUNTIME_LORA_UPDATING=True "
            f"vllm serve {self.vllm_model_path} "
            f"--served-model-name {self.served_model_name} "
            f"--max-model-len {self.max_model_len} "
            f"--enable-lora --max-lora-rank 16 "
            f"--port {self.vllm_port}"
        )
        self._ssh_detached(cmd, self.VLLM_PID_FILE, "/root/vllm.log")
        logger.info(f"Waiting for vLLM (up to {self.startup_timeout}s)...")
        if self._wait_healthy(self.vllm_health_url, "/v1/models", self.startup_timeout):
            logger.info(f"vLLM is ready (serving {self.vllm_model_path} as '{self.served_model_name}').")
            return True
        logger.error("vLLM failed to start. Check /root/vllm.log on remote.")
        return False

    def _start_trainer(self) -> bool:
        resume_arg = ""
        if self.resume_adapter:
            resume_arg = f" --resume_adapter {self.resume_adapter}"
        cmd = (
            f"CUDA_VISIBLE_DEVICES=1 "
            f"python3 {self.local_server_path} "
            f"--model_path {self.trainer_model_path} "
            f"--port {self.trainer_port} "
            f"--checkpoint_dir /workspace/checkpoints"
            f"{resume_arg}"
        )
        self._ssh_detached(cmd, self.TRAINER_PID_FILE, "/workspace/train.log")
        logger.info(f"Waiting for trainer (up to {self.startup_timeout}s)...")
        if self._wait_healthy(self.trainer_health_url, "/health", self.startup_timeout):
            logger.info(f"Trainer server is ready (model: {self.trainer_model_path}).")
            return True
        logger.error("Trainer failed to start. Check /workspace/train.log on remote.")
        return False

    def check_health(self, retries: int = 3, delay: int = 10) -> bool:
        """Mid-run health check with retries. Returns True if both healthy."""
        for attempt in range(retries):
            vllm_ok = self._is_healthy(self.vllm_health_url, "/v1/models")
            trainer_ok = self._is_healthy(self.trainer_health_url, "/health")
            if vllm_ok and trainer_ok:
                return True
            logger.warning(
                f"Health check attempt {attempt+1}/{retries}: "
                f"vLLM={'ok' if vllm_ok else 'FAIL'}, "
                f"trainer={'ok' if trainer_ok else 'FAIL'}"
            )
            if attempt < retries - 1:
                time.sleep(delay)
        return False

    def stop(self):
        """Kill only the recorded PIDs. Called explicitly, never by the loop."""
        for pid_file, name in [
            (self.VLLM_PID_FILE, "vLLM"),
            (self.TRAINER_PID_FILE, "trainer"),
        ]:
            result = self._ssh(f"cat {pid_file} 2>/dev/null", timeout=10)
            if result and result.stdout.strip():
                pid = result.stdout.strip()
                self._ssh(f"kill -9 {pid} 2>/dev/null; rm -f {pid_file}", timeout=10)
                logger.info(f"Stopped {name} (PID {pid})")
            else:
                logger.info(f"No PID file for {name}, skipping")

    _STEP_NAME_RE = re.compile(r"^step_\d+_[A-Za-z0-9_\-]+$")

    def _pull_one(self, name: str, local_dir: str, prune_remote: Optional[str]) -> bool:
        """Copy one adapter directory to the laptop; on success optionally delete a
        superseded step directory (and its vLLM-patched copy) on the remote."""
        dest = os.path.join(local_dir, "checkpoints")
        os.makedirs(dest, exist_ok=True)
        scp_cmd = [
            "scp", "-r", "-q",
            "-P", str(self.ssh_port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30",
            f"root@{self.ssh_host}:/workspace/checkpoints/{name}",
            dest,
        ]
        t0 = time.time()
        try:
            result = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=1800)
        except Exception as e:
            logger.warning(f"Checkpoint pull FAILED for {name}: {e}")
            return False
        if result.returncode != 0:
            logger.warning(f"Checkpoint pull FAILED for {name}: {result.stderr.strip()[:300]}")
            return False
        logger.info(f"Checkpoint pulled: {name} -> {dest} ({time.time() - t0:.0f}s)")
        self._prune_local_adapters(dest, name)

        if prune_remote and self._STEP_NAME_RE.match(prune_remote) and prune_remote != name:
            r = self._ssh(
                f"rm -rf /workspace/checkpoints/{prune_remote} /workspace/checkpoints/{prune_remote}_vllm",
                timeout=30,
            )
            if r is not None and r.returncode == 0:
                logger.info(f"Pruned superseded remote checkpoint: {prune_remote}")
        return True

    def _prune_local_adapters(self, dest: str, newest: str):
        """After ``newest`` has been pulled, delete the adapter this run pulled before
        it unless its step number is a multiple of ``keep_local_every``. Adapters from
        earlier runs are never touched."""
        previous = self._pulled_this_run[-1] if self._pulled_this_run else None
        self._pulled_this_run.append(newest)
        if not previous or previous == newest or self.keep_local_every <= 0:
            return
        m = re.match(r"^step_(\d+)_", previous)
        if not m or not self._STEP_NAME_RE.match(previous):
            return
        if int(m.group(1)) % self.keep_local_every == 0:
            return
        target = os.path.join(dest, previous)
        if os.path.isdir(target) and os.path.dirname(os.path.abspath(target)) == os.path.abspath(dest):
            import shutil
            shutil.rmtree(target, ignore_errors=True)
            logger.info(f"Removed local adapter {previous} (keeping every "
                        f"{self.keep_local_every}th step and the newest)")

    def pull_checkpoint_async(self, name: str, local_dir: str = "./checkpoints_vastai",
                              prune_remote: Optional[str] = None):
        """Queue a background copy of one adapter so the training loop does not wait.
        Pulls run one at a time, in order."""
        if not self._STEP_NAME_RE.match(name):
            logger.warning(f"Not pulling checkpoint with unexpected name: {name}")
            return
        if getattr(self, "_pull_pool", None) is None:
            self._pull_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-pull")
            self._pull_futures = []
        logger.info(f"Queued background checkpoint pull: {name}")
        self._pull_futures.append(self._pull_pool.submit(self._pull_one, name, local_dir, prune_remote))

    def wait_for_pulls(self):
        """Block until queued checkpoint pulls finish (call at the end of a run)."""
        futures = getattr(self, "_pull_futures", [])
        pending = [f for f in futures if not f.done()]
        if pending:
            logger.info(f"Waiting for {len(pending)} checkpoint pull(s) to finish...")
        ok = sum(1 for f in futures if f.result())
        if futures:
            logger.info(f"Checkpoint pulls finished: {ok}/{len(futures)} succeeded")
        if getattr(self, "_pull_pool", None) is not None:
            self._pull_pool.shutdown(wait=True)
            self._pull_pool = None

    # -- Adapter management --

    def load_adapter_into_vllm(self, adapter_name: str, adapter_path: str) -> bool:
        """POST /v1/load_lora_adapter to load adapter into vLLM.

        If vLLM already holds an adapter with this name (left over from an earlier
        run on the same server), unload it and load the new weights instead of
        failing, so a stale adapter can never be served under a new step's name."""
        url = f"{self.vllm_health_url}/v1/load_lora_adapter"
        payload = {"lora_name": adapter_name, "lora_path": adapter_path}
        try:
            resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 400 and "already been loaded" in resp.text:
                logger.warning(
                    f"vLLM already has an adapter named '{adapter_name}' (stale, from an "
                    f"earlier run); unloading it and loading the new one."
                )
                if not self.unload_adapter_from_vllm(adapter_name):
                    return False
                resp = requests.post(url, json=payload, timeout=60)
            if resp.status_code == 200:
                logger.info(f"Loaded adapter '{adapter_name}' into vLLM from {adapter_path}")
                return True
            logger.error(f"Failed to load adapter into vLLM: {resp.status_code} {resp.text[:200]}")
            return False
        except Exception as e:
            logger.error(f"Failed to load adapter into vLLM: {e}")
            return False

    def unload_stale_adapters(self) -> int:
        """Unload every LoRA adapter vLLM currently holds. Called once at run start so
        adapters from earlier runs cannot be served by mistake."""
        try:
            data = requests.get(f"{self.vllm_health_url}/v1/models", timeout=15).json().get("data", [])
        except Exception as e:
            logger.warning(f"Could not list vLLM models to clear stale adapters: {e}")
            return 0
        stale = [m.get("id") for m in data
                 if m.get("id") and m.get("id") != self.served_model_name and m.get("parent")]
        for name in stale:
            self.unload_adapter_from_vllm(name)
        if stale:
            logger.info(f"Cleared {len(stale)} stale adapter(s) from vLLM: {stale}")
        return len(stale)

    def unload_adapter_from_vllm(self, adapter_name: str) -> bool:
        """POST /v1/unload_lora_adapter to remove adapter from vLLM."""
        try:
            url = f"{self.vllm_health_url}/v1/unload_lora_adapter"
            resp = requests.post(url, json={"lora_name": adapter_name}, timeout=30)
            if resp.status_code == 200:
                logger.info(f"Unloaded adapter '{adapter_name}' from vLLM")
                return True
            else:
                logger.warning(f"Unload adapter returned {resp.status_code}: {resp.text[:200]}")
                return False
        except Exception as e:
            logger.warning(f"Failed to unload adapter: {e}")
            return False

    def verify_adapter_active(self, adapter_name: str) -> bool:
        """Send a fixed prompt to both the base model and the adapter at temperature 0
        with logprobs. Fail if the outputs are identical (adapter not applied)."""
        test_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        url = f"{self.vllm_health_url}/v1/chat/completions"

        try:
            base_resp = requests.post(url, json={
                "model": self.served_model_name,
                "messages": test_messages,
                "temperature": 0, "max_tokens": 20,
                "logprobs": True, "top_logprobs": 1,
            }, timeout=30).json()

            adapter_resp = requests.post(url, json={
                "model": adapter_name,
                "messages": test_messages,
                "temperature": 0, "max_tokens": 20,
                "logprobs": True, "top_logprobs": 1,
            }, timeout=30).json()

            base_text = base_resp["choices"][0]["message"]["content"]
            adapter_text = adapter_resp["choices"][0]["message"]["content"]

            # Compare logprobs if available
            base_lps = base_resp["choices"][0].get("logprobs", {}).get("content", [])
            adapter_lps = adapter_resp["choices"][0].get("logprobs", {}).get("content", [])

            if base_lps and adapter_lps:
                base_sum = sum(t["logprob"] for t in base_lps[:5] if t.get("logprob") is not None)
                adapter_sum = sum(t["logprob"] for t in adapter_lps[:5] if t.get("logprob") is not None)
                diff = abs(base_sum - adapter_sum)
                logger.info(
                    f"Adapter verification: base_lp_sum={base_sum:.4f}, "
                    f"adapter_lp_sum={adapter_sum:.4f}, diff={diff:.4f}"
                )
                if diff < 1e-6:
                    logger.error("ADAPTER VERIFICATION FAILED: logprobs identical to base model!")
                    return False
            elif base_text == adapter_text:
                logger.warning("Adapter outputs match base (no logprobs to compare)")
                return False

            logger.info("Adapter verification passed: outputs differ from base model")
            return True
        except Exception as e:
            logger.error(f"Adapter verification failed: {e}")
            return False


# ---------------------------------------------------------------------------
# Evaluation (unchanged)
# ---------------------------------------------------------------------------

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


# Copied task inputs at or above this size (the databases) are deleted from a rollout's
# folder once the rollout has been evaluated. 0 keeps everything.
ROLLOUT_INPUT_PRUNE_BYTES = 1_000_000


def remove_copied_inputs(rollout_dir: str, source_dir: str,
                         min_bytes: Optional[int] = None) -> int:
    """Delete from ``rollout_dir`` the large files that were copied in from
    ``source_dir`` (same relative path). Files the agent created, such as result.csv,
    and small inputs are kept. Returns the number of bytes freed."""
    if min_bytes is None:
        min_bytes = ROLLOUT_INPUT_PRUNE_BYTES
    if min_bytes <= 0 or not os.path.isdir(rollout_dir) or not os.path.isdir(source_dir):
        return 0
    rollout_abs, source_abs = os.path.abspath(rollout_dir), os.path.abspath(source_dir)
    if rollout_abs == source_abs or rollout_abs.startswith(source_abs + os.sep):
        return 0
    freed = 0
    for root, _dirs, files in os.walk(source_abs):
        for name in files:
            rel = os.path.relpath(os.path.join(root, name), source_abs)
            target = os.path.join(rollout_abs, rel)
            if os.path.islink(target) or not os.path.isfile(target):
                continue
            size = os.path.getsize(target)
            if size < min_bytes:
                continue
            try:
                os.remove(target)
                freed += size
            except OSError as e:
                logger.warning(f"Could not remove copied input {target}: {e}")
    return freed


def evaluate_rollout(instance_id: str, rollout_mnt_dir: str, gold_dir: str) -> Dict[str, Any]:
    eval_standard_path = os.path.join(gold_dir, "spider2lite_eval.jsonl")
    gold_exec_dir = os.path.join(gold_dir, "exec_result")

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

    pred_csv = os.path.join(rollout_mnt_dir, "result.csv")
    if not os.path.exists(pred_csv):
        logger.warning(f"Eval [{instance_id}]: No result.csv found in {rollout_mnt_dir}")
        return {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": "no result.csv"}

    try:
        pred_df = pd.read_csv(pred_csv)
    except Exception as e:
        logger.warning(f"Eval [{instance_id}]: Failed to read result.csv: {e}")
        return {"success": False, "exec_acc": 0.0, "partial_acc": 0.0, "error": str(e)}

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
    return {"success": score == 1, "exec_acc": float(score), "partial_acc": 0.0}


def load_task_configs(dataset_path: str) -> List[Dict[str, Any]]:
    tasks = []
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    tasks.append(json.loads(line))
    return tasks


# ---------------------------------------------------------------------------
# Single rollout
# ---------------------------------------------------------------------------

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
    distractors: Optional[List[Dict[str, Any]]] = None,
    progress_callback=None,
    temperature: float = 0.9,
    use_stage2: bool = False,
    use_plan: bool = True,
    plan_steps: int = 8,
    check_result: bool = True,
    clear_before_solve: bool = True,
) -> Dict[str, Any]:
    """Run one complete AgeMem rollout (Stage 2 only with use_stage2). Thread-safe."""
    logger.info(f"--- Rollout {k+1}/{num_rollouts_K} for Task {instance_id} ---")

    env_config = {
        "image_name": "spider_agent-image",
        "init_args": {"name": f"{instance_id}_r{k}", "work_dir": "/workspace"}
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

    agent = AgeMemAgent(model=model, max_tokens=16384, temperature=temperature)

    # Same as loading initial_memory_store then memory_store_file into this rollout's
    # empty store, but the bank is built once per task and copied to each rollout.
    loaded_counts = agent.memory_store.load_memory_files(
        [p for p in (initial_memory_store, memory_store_file) if p]
    )
    has_loaded_memories = any(c > 0 for c in loaded_counts)

    # Snapshot of the store this rollout starts from, so the reward can score only
    # the memories the rollout itself adds or maintains.
    initial_memory_snapshot = agent.memory_store.get_all_memories() if has_loaded_memories else []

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
        use_stage2=use_stage2,
        use_plan=use_plan,
        max_plan_steps=plan_steps,
        check_result=check_result,
        clear_before_solve=clear_before_solve,
    )

    try:
        unified_trajectory = pipeline.run_unified_pipeline(
            rollout_task,
            preserve_initial_memory=has_loaded_memories,
            distractors=distractors,
        )

        unified_trajectory["initial_memory_store"] = initial_memory_snapshot
        # Gold SQL is attached only after the rollout has finished; the agent never sees it.
        gold_sql_path = os.path.join(gold_dir, "sql", f"{instance_id}.sql") if gold_dir else None
        if gold_sql_path and os.path.exists(gold_sql_path):
            with open(gold_sql_path, "r", encoding="utf-8") as f:
                unified_trajectory["gold_sql"] = f.read()
        else:
            unified_trajectory["gold_sql"] = None
        # Column names of the task's database, for the extra-column discount on memories
        unified_trajectory["schema_columns"] = load_task_schema(
            os.path.join(source_data_dir, instance_id)).get("columns", [])
    finally:
        # Always remove the rollout's container, even if the agent raised
        env.close()

    eval_result = evaluate_rollout(instance_id, rollout_mnt_dir, gold_dir)
    logger.info(f"Rollout {k} eval: exec_acc={eval_result['exec_acc']}, error={eval_result.get('error', 'none')}")
    # The database copies are no longer needed once the result has been scored
    freed = remove_copied_inputs(rollout_mnt_dir, os.path.join(source_data_dir, instance_id))
    if freed:
        logger.info(f"Rollout {k}: removed copied inputs from its folder ({freed / 1e6:.0f} MB)")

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


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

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
    use_stage2: bool = False,
    use_plan: bool = True,
    plan_steps: int = 8,
    check_result: bool = True,
    clear_before_solve: bool = True,
    beta: float = 0.1,
    train: bool = False,
    learning_rate: float = 1e-5,
    clip_eps: float = 0.0,
    gradient_accumulation_steps: int = 16,
    max_seq_len: int = 32768,
    save_checkpoint_every: int = 5,
    parallel_rollouts: int = 1,
    temperature: float = 0.9,
    server_manager: Optional[ServerManager] = None,
    sigma_floor: float = 0.1,
    max_train_steps: int = 20,
    max_train_prompt_chars: int = 0,
    split_train: Optional[Tuple[int, int, int]] = None,
    base_model_name: str = "",
    train_on_all_failed: bool = False,
    train_on_all_correct: bool = False,
    adv_norm: str = "none",
    dual_clip_c: float = 0.0,
    step_offset: int = 0,
    freeze_memory: bool = False,
):
    s1_steps = max_stage1_steps if max_stage1_steps is not None else 30
    s2_steps = max_stage2_steps if max_stage2_steps is not None else 30
    s3_steps = max_stage3_steps if max_stage3_steps is not None else 30

    s2_label = s2_steps if use_stage2 else (f"plan {plan_steps}" if use_plan else "off")
    logger.info(f"Stage step budgets: S1={s1_steps}, S2={s2_label}, S3={s3_steps}")
    logger.info(f"Rollouts per task: K={num_rollouts_K}, temperature={temperature}")
    logger.info(f"Training output directory: {output_dir}")
    if initial_memory_store:
        logger.info(f"Initial Memory Store: {initial_memory_store}")

    os.makedirs(output_dir, exist_ok=True)
    grpo_engine = StepwiseGRPO(beta=beta, clip_eps=clip_eps, sigma_floor=sigma_floor,
                               adv_norm=adv_norm)

    training_client = None
    if train:
        training_client = GRPOTrainingClient()
        logger.info(f"GRPO training ENABLED: lr={learning_rate}, beta={beta}, "
                     f"clip_eps={clip_eps}, dual_clip_c={dual_clip_c or 'off'}, adv_norm={adv_norm}"
                     + (f", sigma_floor={sigma_floor}" if adv_norm == "std" else "")
                     + f", skip all-failed={not train_on_all_failed}, "
                     f"skip all-correct={not train_on_all_correct}")

    checkpoint_file = os.path.join(output_dir, "checkpoint_latest.json")
    memory_store_file = os.path.join(output_dir, "agemem_store_latest.json")
    # Memory embeddings by text, shared by every run under the output root, so a
    # resumed run does not re-embed the whole bank. Safe to delete: it is rebuilt.
    embedding_cache_file = os.path.join(os.path.dirname(os.path.abspath(output_dir)),
                                        EMBEDDING_CACHE_NAME)
    Embedder.load_text_cache(embedding_cache_file)
    final_model_policy_file = os.path.join(output_dir, "final_trained_model_policy.json")

    start_task_idx = 0
    # step_offset = tasks finished in earlier runs (--skip_done_in), so adapter
    # names count tasks across runs: a resumed run continues at step_{offset+1}.
    training_stats = {"completed_tasks": [], "task_rewards": {}, "global_step": step_offset}
    batch_data = []

    if resume and os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                saved_ckpt = json.load(f)
                start_task_idx = saved_ckpt.get("last_task_index", 0) + 1
                training_stats = saved_ckpt.get("training_stats", training_stats)
            logger.info(f"Resuming from task index {start_task_idx}")
        except Exception as e:
            logger.warning(f"Could not load checkpoint ({e}), starting from task 0.")

    # Ensure both servers are healthy before starting
    if server_manager:
        if not server_manager.ensure_servers():
            logger.error("Failed to start servers. Aborting.")
            return
        server_manager.unload_stale_adapters()

    # Track current vLLM model name (base or adapter)
    current_vllm_model = f"vllm/{base_model_name}" if server_manager else model
    previous_adapter_name = None

    # With --resume_adapter, rollouts must come from the same adapter the trainer
    # holds, not the base model. Export the trainer's adapter (patched for vLLM),
    # load it into vLLM and verify it before the first task. Fail closed.
    if server_manager and server_manager.resume_adapter:
        resume_client = training_client or GRPOTrainingClient()
        resume_name = "resume_" + os.path.basename(server_manager.resume_adapter.rstrip("/"))
        try:
            if getattr(server_manager, "trainer_was_running", False):
                # A trainer that was already up did not start from --resume_adapter
                resume_client.load_checkpoint(path=server_manager.resume_adapter)
            save_result = resume_client.save_checkpoint(name=resume_name, patch_for_vllm=True)
            if not server_manager.load_adapter_into_vllm(resume_name, save_result["patched_path"]):
                raise RuntimeError("load_adapter_into_vllm returned False")
            if not server_manager.verify_adapter_active(resume_name):
                raise RuntimeError("adapter outputs identical to base model")
        except Exception as e:
            logger.error(f"Could not serve resumed adapter {server_manager.resume_adapter} "
                         f"in vLLM ({e}). Aborting rather than sampling from the base model.")
            return
        current_vllm_model = f"vllm/{resume_name}"
        previous_adapter_name = resume_name
        logger.info(f"Resumed adapter is live: rollouts will use {current_vllm_model}")
    consecutive_handoff_failures = 0
    distractor_gen = DistractorGenerator()

    task_bar = tqdm(range(start_task_idx, len(tasks)), desc="Tasks", unit="task",
                    position=0, leave=True, dynamic_ncols=True)
    detail_bar = tqdm(total=1, desc="Starting...", position=1, leave=True,
                      bar_format="{desc}", dynamic_ncols=True)

    for task_idx in task_bar:
        task = tasks[task_idx]
        instance_id = task.get("instance_id", f"task_{task_idx}")
        task_round = task.get("_round")
        task_out_dir = round_output_dir(output_dir, task)
        os.makedirs(task_out_dir, exist_ok=True)
        run_key = f"{instance_id}@round{task_round}" if task_round else instance_id
        task_bar.set_postfix_str(run_key)
        logger.info(f"\n{'='*60}")
        logger.info(f"Task [{task_idx+1}/{len(tasks)}] ID [{instance_id}]"
                    + (f" round {task_round}" + ("" if task.get("_train", True) else " (evaluation, no training)")
                       if task_round else "")
                    + f": {task.get('question', '')[:60]}...")
        logger.info(f"{'='*60}")

        # Mid-run health check
        if server_manager and not server_manager.check_health():
            logger.error(f"Servers unhealthy at task {instance_id}. Stopping run.")
            break

        # Generate distractors once for this task, shared across all K rollouts
        # (only Stage 2 uses them)
        task_distractors = distractor_gen.generate_distractors(
            target_query=task.get("question", ""),
            num_distractors=4,
            topic=task.get("type", "general"),
        ) if use_stage2 else None

        group_trajectories = [None] * num_rollouts_K
        eval_results = [None] * num_rollouts_K
        old_log_probs = [None] * num_rollouts_K
        new_log_probs = [None] * num_rollouts_K
        all_accumulated_memories = []

        progress_lock = threading.Lock()
        def _progress_callback(k_idx, stage, step, total):
            with progress_lock:
                detail_bar.set_description_str(f"R{k_idx+1}/{num_rollouts_K} | {stage} {step+1}/{total}")

        max_workers = min(parallel_rollouts, num_rollouts_K)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _run_single_rollout,
                    k, num_rollouts_K, task, instance_id,
                    source_data_dir, task_out_dir, current_vllm_model,
                    s1_steps, s2_steps, s3_steps,
                    initial_memory_store, None if freeze_memory else memory_store_file, gold_dir,
                    task_distractors, _progress_callback, temperature,
                    use_stage2, use_plan, plan_steps, check_result, clear_before_solve,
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

        # Compute Group Relative Advantages
        processed_group, group_skipped = grpo_engine.compute_group_advantages(group_trajectories, eval_results)

        # Keep only the numbers the end-of-run J(θ) report reads. The full
        # steps (prompts, responses) are hundreds of MB per task and used to
        # pile up here until the laptop ran out of RAM.
        batch_data.append({
            "instance_id": instance_id,
            "processed_group": slim_processed_group(processed_group),
            "old_log_probs": copy.deepcopy(old_log_probs),
            "new_log_probs": copy.deepcopy(new_log_probs),
            "ref_log_probs": copy.deepcopy(old_log_probs),
        })

        task_rewards = [r_k for r_k, _, _ in processed_group]
        task_advantages = [A_T for _, A_T, _ in processed_group]
        logger.info(f"Task [{instance_id}] rewards={[f'{r:.4f}' for r in task_rewards]}, "
                     f"advantages={[f'{a:.4f}' for a in task_advantages]}, skipped={group_skipped}")

        # === GRPO Weight Training Phase ===
        train_result = None
        train_skip_reason = None
        if not task.get("_train", True):
            train_skip_reason = "evaluation round"
            logger.info(f"Evaluation round: no GRPO update for {instance_id}")
        elif group_skipped:
            train_skip_reason = "no reward variance"
        elif not train_on_all_failed and all_rollouts_failed(eval_results):
            # Every rollout missed the gold answer: the only contrast left is style
            # (step count, memory use), so don't train on it.
            train_skip_reason = "all rollouts failed"
            logger.info(f"Skipping GRPO update for {instance_id}: all {num_rollouts_K} rollouts failed")
        elif not train_on_all_correct and all_rollouts_correct(eval_results):
            # Every rollout is right: same style-only contrast as the all-failed case.
            train_skip_reason = "all rollouts correct"
            logger.info(f"Skipping GRPO update for {instance_id}: all {num_rollouts_K} rollouts correct")
        if training_client is not None and train_skip_reason is None:
            experience_buffer = []
            skipped_steps = 0
            for rollout_idx, (r_k, A_T, annotated_steps) in enumerate(processed_group):
                # Per-step memory credit (gold terms each Add / Retrieve step brought in)
                bd = (grpo_engine.last_breakdowns[rollout_idx]
                      if rollout_idx < len(getattr(grpo_engine, "last_breakdowns", []) or []) else {})
                memory_scores = {(m.get("stage"), m.get("step_idx")): m.get("score", 0.0)
                                 for m in (bd.get("memory", {}) or {}).get("relevance_steps", []) or []}
                for step in annotated_steps:
                    action_str = step.get("action", "")
                    if is_file_look_bash(action_str):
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
                            "rollout": rollout_idx,
                            "stage": step.get("stage"),
                            "step_idx": step.get("step_idx"),
                            "action": action_str,
                            "memory_score": memory_scores.get((step.get("stage"), step.get("step_idx")), 0.0),
                            "prompt_chars": sum(len(str(m.get("content", ""))) for m in msgs),
                        })
            if skipped_steps:
                logger.info(f"Filtered out {skipped_steps} exploratory Bash steps")

            total_candidates = len(experience_buffer)
            experience_buffer = select_training_steps(
                experience_buffer, max_train_steps, seed=instance_id,
                max_prompt_chars=max_train_prompt_chars or None,
                split=split_train,
            )
            counts = {}
            for e in experience_buffer:
                counts[e.get("select_class", "?")] = counts.get(e.get("select_class", "?"), 0) + 1
            logger.info(
                f"Selected {len(experience_buffer)}/{total_candidates} steps for training "
                f"(cap={max_train_steps}; solve={counts.get('solve', 0)}, plan={counts.get('plan', 0)}, "
                f"memory={counts.get('memory', 0)}, other={counts.get('other', 0)}, "
                f"final Terminate={counts.get('finish', 0)})"
            )

            if experience_buffer:
                exp_path = os.path.join(task_out_dir, f"{instance_id}_experience_buffer.json")
                with open(exp_path, "w", encoding="utf-8") as f:
                    json.dump(experience_buffer, f)

                logger.info(f"Sending {len(experience_buffer)} steps for GRPO update...")
                try:
                    train_result = training_client.train(
                        experience_buffer=experience_buffer,
                        beta=beta,
                        clip_eps=clip_eps,
                        dual_clip_c=dual_clip_c,
                        learning_rate=learning_rate,
                        gradient_accumulation_steps=gradient_accumulation_steps,
                        max_seq_len=max_seq_len,
                        checkpoint_every=save_checkpoint_every,
                    )
                    if train_result.get("error"):
                        logger.error(f"GRPO update error: {train_result['error']}")
                    else:
                        logger.info(f"GRPO update: loss={train_result.get('loss', 'N/A')}, "
                                    f"kl={train_result.get('mean_kl', 'N/A')}, "
                                    f"mean_rho={train_result.get('mean_ratio', 'N/A')}, "
                                    f"max_rho={train_result.get('max_ratio', 'N/A')}, "
                                    f"clip_frac={train_result.get('clip_frac', 'N/A')}, "
                                    f"dual_clip_frac={train_result.get('dual_clip_frac', 'N/A')}, "
                                    f"neg_over_3x={train_result.get('neg_over_3x_tokens', 'N/A')}/"
                                    f"{train_result.get('total_tokens', 'N/A')} tokens, "
                                    f"vllm_gap={train_result.get('vllm_logprob_gap_mean', 'N/A')}")
                except Exception as e:
                    logger.error(f"GRPO training request failed: {e}")
                    train_result = {"error": str(e)}

                train_succeeded = train_result and not train_result.get("error")
                if train_succeeded and server_manager:
                    step_name = (f"step_{training_stats['global_step'] + 1}_{instance_id}"
                                 + (f"_round{task_round}" if task_round else ""))
                    handoff_ok = False
                    failed_adapter_to_unload = None
                    superseded_adapter = None

                    try:
                        # 1. Save checkpoint + patch for vLLM in one call
                        save_result = training_client.save_checkpoint(
                            name=step_name, patch_for_vllm=True,
                        )
                        training_client.save_checkpoint(name="latest")
                        remote_patched_path = save_result["patched_path"]
                        logger.info(
                            f"Trainer checkpoint saved + patched: {step_name} "
                            f"({save_result.get('keys_renamed', '?')} keys renamed)"
                        )

                        # 2. Load patched adapter into vLLM
                        if not server_manager.load_adapter_into_vllm(step_name, remote_patched_path):
                            raise RuntimeError("load_adapter_into_vllm returned False")
                        failed_adapter_to_unload = step_name

                        # 3. Verify adapter is active (every adapter, including the first)
                        if not server_manager.verify_adapter_active(step_name):
                            raise RuntimeError("Adapter verification failed: logprobs identical to base")

                        # All steps passed — commit the hand-off
                        failed_adapter_to_unload = None
                        if previous_adapter_name:
                            server_manager.unload_adapter_from_vllm(previous_adapter_name)
                            superseded_adapter = previous_adapter_name
                        current_vllm_model = f"vllm/{step_name}"
                        previous_adapter_name = step_name
                        consecutive_handoff_failures = 0
                        handoff_ok = True
                        logger.info(f"Future rollouts will use model: {current_vllm_model}")

                    except Exception as e:
                        consecutive_handoff_failures += 1
                        logger.error(
                            f"Adapter hand-off FAILED (attempt {consecutive_handoff_failures}/2): {e}. "
                            f"Keeping previous adapter: {previous_adapter_name or 'base model'}"
                        )
                        if failed_adapter_to_unload:
                            server_manager.unload_adapter_from_vllm(failed_adapter_to_unload)

                        if consecutive_handoff_failures >= 2:
                            logger.error("2 consecutive hand-off failures — aborting after save.")

                    # Copy the new adapter to the laptop in the background (does not block
                    # the next task). The superseded remote copy is pruned only after this
                    # pull succeeds and only if the hand-off succeeded.
                    server_manager.pull_checkpoint_async(
                        step_name, prune_remote=superseded_adapter if handoff_ok else None,
                    )
            else:
                logger.warning(f"No training experience for task {instance_id}")

        detail_bar.set_description_str(f"R{num_rollouts_K}/{num_rollouts_K} | done")

        # Save trajectory results
        out_path = os.path.join(task_out_dir, f"{instance_id}_agemem_grpo.json")
        summary_log = {
            "instance_id": instance_id,
            "round": task_round,
            "question": task.get("question", ""),
            "num_rollouts_K": num_rollouts_K,
            "rollout_rewards": task_rewards,
            "rollout_advantages": task_advantages,
            "eval_results": eval_results,
            "reward_breakdowns": getattr(grpo_engine, "last_breakdowns", None),
            "group_trajectories": group_trajectories,
            "train_result": train_result,
            "train_skip_reason": train_skip_reason,
            "model_used": current_vllm_model,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_log, f, indent=2)

        training_stats["completed_tasks"].append(run_key)
        training_stats["task_rewards"][run_key] = task_rewards
        training_stats["global_step"] += 1

        checkpoint_data = {
            "last_task_index": task_idx,
            "last_instance_id": instance_id,
            "training_stats": training_stats,
            "current_adapter": previous_adapter_name,
        }
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=2)

        if all_accumulated_memories and not freeze_memory:
            unique_mems = {}
            for m in all_accumulated_memories:
                unique_mems[m.get("memory_id", str(len(unique_mems)))] = m
            with open(memory_store_file, "w", encoding="utf-8") as f:
                json.dump(list(unique_mems.values()), f, indent=2)
        try:
            n_cached = Embedder.save_text_cache(embedding_cache_file)
            logger.info(f"Embedding cache: {n_cached} memory texts saved to {embedding_cache_file}")
        except Exception as e:
            logger.warning(f"Could not save embedding cache: {e}")

        logger.info(f"Saved: {out_path}")

        if consecutive_handoff_failures >= 2:
            logger.error("Aborting training run after saving trajectory and checkpoint.")
            break

    detail_bar.close()
    task_bar.close()

    if server_manager:
        server_manager.wait_for_pulls()

    J_theta, batch_stats = grpo_engine.compute_batch_objective(batch_data)
    logger.info(f"\nBatch Objective J(theta) = {J_theta:.6f}, |E| = {batch_stats['E']}")

    batch_obj_file = os.path.join(output_dir, "batch_objective.json")
    with open(batch_obj_file, "w", encoding="utf-8") as f:
        json.dump(batch_stats, f, indent=2)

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
        "final_stats": training_stats,
    }
    with open(final_model_policy_file, "w", encoding="utf-8") as f:
        json.dump(final_policy_data, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info("AgeMem GRPO Training Run Completed!")
    logger.info(f"J(theta) = {J_theta:.6f}")
    logger.info(f"Output: {os.path.abspath(output_dir)}")
    logger.info(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Run AgeMem Spider-Agent GRPO Training Pipeline")
    parser.add_argument("--dataset_path", type=str, default="../../spider2-lite/spider2-lite.jsonl")
    parser.add_argument("--full_training", action="store_true")
    parser.add_argument("--task_id", type=str, default=None)
    parser.add_argument("--sample", type=str, default=None)
    parser.add_argument("--no_sf", action="store_true", default=False)
    parser.add_argument("--max_tasks", type=int, default=None)
    parser.add_argument("--num_rollouts", type=int, default=3)
    parser.add_argument("--model", type=str, default="gpt-4o")
    parser.add_argument("--output_dir", type=str, default="./agemem_training_results")
    parser.add_argument("--max_stage1_steps", type=int, default=None)
    parser.add_argument("--max_stage2_steps", type=int, default=None)
    parser.add_argument("--max_stage3_steps", type=int, default=None)
    parser.add_argument("--stage2", action="store_true", default=False,
                        help="Run the legacy three-stage rollout: question hidden in Stage 1, "
                             "context reset, then the Stage 2 distractor exercise. Off by default: "
                             "Stage 1 sees the question and Stage 3 continues in its context.")
    parser.add_argument("--no_plan", action="store_true", default=False,
                        help="Skip the plan stage (Submit_plan before Stage 3).")
    parser.add_argument("--max_plan_steps", type=int, default=8,
                        help="Step budget of the plan stage.")
    parser.add_argument("--no_result_check", action="store_true", default=False,
                        help="Do not check result.csv by rules when the agent terminates.")
    parser.add_argument("--rounds", type=int, default=1,
                        help="Train on the selected tasks this many times in a row (results "
                             "go to round1/, round2/, ... in the run folder)")
    parser.add_argument("--eval_round", action="store_true", default=False,
                        help="After the training rounds, run the tasks once more without "
                             "training, to measure the final adapter")
    parser.add_argument("--freeze_memory", action="store_true", default=False,
                        help="Every rollout starts from --initial_memory_store (empty if not "
                             "given) and new memories are not carried to later tasks or rounds")
    parser.add_argument("--keep_rollout_inputs", action="store_true", default=False,
                        help="Keep the database copies in each rollout's output folder "
                             "(by default they are deleted after the rollout is scored)")
    parser.add_argument("--keep_context", action="store_true", default=False,
                        help="Let Stage 3 continue in the conversation of the earlier stages. Off by "
                             "default: the conversation is cleared and files made before Stage 3 are "
                             "deleted, so only memories and the plan carry over.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initial_memory_store", type=str, default=None)
    parser.add_argument("--gold_dir", type=str, default="../../spider2-lite/evaluation_suite/gold")
    parser.add_argument("--beta", type=float, default=0.0,
                        help="KL penalty weight. 0 = no KL term (KL is still sampled "
                             "on every 4th step and logged as a health metric)")
    parser.add_argument("--dual_clip_c", type=float, default=0.0,
                        help="Dual-clip PPO: for negative-advantage tokens, floor the "
                             "objective at c*A (typical c=3). 0 = off")
    parser.add_argument("--adv_norm", choices=["none", "std"], default="none",
                        help="'none' = Dr. GRPO advantages (R - mean); "
                             "'std' = divide by group std (old behaviour)")
    parser.add_argument("--home_local", action="store_true", default=False)
    parser.add_argument("--train", action="store_true", default=False)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--clip_eps", type=float, default=0.0,
                        help="Ratio clipping epsilon (0 = unclipped, as in paper)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=32768)
    parser.add_argument("--save_checkpoint_every", type=int, default=5,
                        help="Save trainer checkpoint every N optimizer steps")
    parser.add_argument("--parallel_rollouts", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.9,
                        help="Sampling temperature for every rollout (was fixed at 0.7)")
    parser.add_argument("--sigma_floor", type=float, default=0.1,
                        help="Min denominator for group advantage normalization")
    parser.add_argument("--train_on_all_correct", action="store_true", default=False,
                        help="Also train on tasks where every rollout is right "
                             "(default: skip them; only the style-based rewards differ)")
    parser.add_argument("--train_on_all_failed", action="store_true", default=False,
                        help="Also train on tasks where every rollout is wrong "
                             "(default: skip them; only the style-based rewards differ)")
    parser.add_argument("--max_train_steps", type=int, default=20,
                        help="Cap on training steps per task: 60%% Stage 3 solve steps, 20%% plan "
                             "steps, the rest memory steps that earned credit (0 = no cap)")
    parser.add_argument("--split_train", type=str, default=None,
                        help="Training steps per task for stage 1,2,3, e.g. 8,8,16: memory steps that "
                             "earned credit, plan steps, Stage 3 solve steps. If they total less than "
                             "--max_train_steps the rest goes to other steps (exploration SQL, context "
                             "tools). Default: 60%% solve, 20%% plan, rest memory.")
    parser.add_argument("--max_train_prompt_chars", type=int, default=0,
                        help="Drop training steps whose prompt is longer than this many characters "
                             "(0 = no limit). Use if the trainer GPU runs out of memory.")
    parser.add_argument("--ssh_host", type=str, default=None)
    parser.add_argument("--ssh_port", type=int, default=22)
    parser.add_argument("--max_model_len", type=int, default=32768)
    parser.add_argument("--vllm_model_path", type=str,
                        default=ServerManager.DEFAULT_VLLM_MODEL,
                        help="Model path for vLLM (INT4 compressed-tensors build)")
    parser.add_argument("--served_model_name", type=str,
                        default=ServerManager.DEFAULT_SERVED_NAME,
                        help="Name vLLM serves the model under (--served-model-name)")
    parser.add_argument("--trainer_model_path", type=str,
                        default=ServerManager.DEFAULT_TRAINER_MODEL,
                        help="Model path for trainer (bitsandbytes nf4)")
    parser.add_argument("--keep_local_adapters_every", type=int, default=10,
                        help="On the laptop keep every Nth step's adapter plus the newest; "
                             "others pulled by this run are deleted (0 = keep all)")
    parser.add_argument("--continue_from", type=str, default=None,
                        help="Continue after an earlier run folder: skips every task it (and "
                             "the runs it continued) finished, resumes from its newest adapter "
                             "and loads its memory store, unless those are given explicitly")
    parser.add_argument("--skip_done_in", action="append", default=[],
                        help="Skip tasks that already have <task>_agemem_grpo.json in this "
                             "run folder (repeatable), to continue after an earlier run")
    parser.add_argument("--resume_adapter", type=str, default=None,
                        help="Path to existing adapter on remote for trainer resume")

    args = parser.parse_args()
    start_log_file()
    if args.keep_rollout_inputs:
        global ROLLOUT_INPUT_PRUNE_BYTES
        ROLLOUT_INPUT_PRUNE_BYTES = 0

    API_PREFIXES = ("gpt", "o1", "claude", "azure", "mixtral", "deepseek",
                    "codellama", "mistralai", "gemini")
    if args.home_local:
        os.environ.setdefault("LOCAL_API_BASE", "https://spiderhunter.stream")
        os.environ.setdefault("LOCAL_TRAIN_BASE", "https://spiderhunter.stream")
        if not args.model.startswith("local/"):
            args.model = f"local/{args.model}"
    elif args.ssh_host:
        args.model = f"vllm/{args.served_model_name}"
    elif not args.model.startswith(API_PREFIXES) and not args.model.startswith(("local/", "vllm/")):
        if not args.model.startswith("local/"):
            args.model = f"local/{args.model}"

    # The served model name is the fixed name vLLM uses for the base model
    base_model_name = args.served_model_name

    tasks = load_task_configs(args.dataset_path)
    if not tasks:
        logger.error(f"No tasks loaded from {args.dataset_path}")
        sys.exit(1)

    if args.no_sf:
        before = len(tasks)
        tasks = [t for t in tasks if "sf" not in t.get("instance_id", "")]
        logger.info(f"--no_sf: filtered {before - len(tasks)} Snowflake tasks ({len(tasks)} remaining)")

    if args.sample:
        import random
        counts = [int(x) for x in args.sample.split(",")]
        assert len(counts) == 3, "--sample requires exactly 3 values: easy,medium,hard"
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
                logger.warning(f"Requested {n} {label} but only {len(pool)} available")
                sampled.extend(pool)
            else:
                sampled.extend(random.sample(pool, n))
        random.shuffle(sampled)
        tasks = sampled
        logger.info(f"Sampled {len(tasks)} tasks: {[t['instance_id'] for t in tasks]}")
    elif args.task_id:
        task_ids = [tid.strip() for tid in args.task_id.split(",")]
        tasks = [t for t in tasks if t.get("instance_id") in task_ids]

    if args.continue_from:
        cf = args.continue_from.rstrip("/")
        if not os.path.isdir(cf):
            parser.error(f"--continue_from: not a folder: {cf}")
        args.skip_done_in = [cf] + list(args.skip_done_in)
        if not args.initial_memory_store:
            store = os.path.join(cf, "agemem_store_latest.json")
            if os.path.exists(store):
                args.initial_memory_store = store
        if not args.resume_adapter:
            name = latest_adapter_in(cf)
            if name is None:
                parser.error(f"--continue_from: no trained adapter found in {cf}; "
                             f"pass --resume_adapter explicitly")
            args.resume_adapter = f"{REMOTE_CHECKPOINT_DIR}/{name}"
        logger.info(f"--continue_from {cf}: resume_adapter={args.resume_adapter}, "
                    f"initial_memory_store={args.initial_memory_store}")

    step_offset = 0
    inherited_done = set()
    if args.skip_done_in:
        for d in args.skip_done_in:
            if not os.path.isdir(d):
                parser.error(f"--skip_done_in: not a folder: {d}")
        before = len(tasks)
        inherited_done = done_tasks_in(args.skip_done_in)
        tasks = filter_done_tasks(tasks, args.skip_done_in)
        step_offset = before - len(tasks)
        logger.info(f"--skip_done_in: skipped {before - len(tasks)} finished task(s), "
                    f"{len(tasks)} left; adapter names continue from step_{step_offset + 1}")

    if args.max_tasks and args.max_tasks > 0:
        tasks = tasks[:args.max_tasks]

    if args.rounds > 1 or args.eval_round:
        if args.continue_from or args.skip_done_in:
            parser.error("--rounds / --eval_round cannot be combined with --continue_from or "
                         "--skip_done_in; resume with --resume_adapter instead")
        logger.info(f"Rounds: {args.rounds} training round(s)"
                    + (" + 1 evaluation round" if args.eval_round else "")
                    + f" over {len(tasks)} task(s): {[t.get('instance_id') for t in tasks]}")
        tasks = expand_rounds(tasks, args.rounds, args.eval_round)
    if args.freeze_memory:
        logger.info("Memory frozen: every rollout starts from "
                    + (args.initial_memory_store or "an empty store")
                    + "; new memories are not carried over")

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
    if args.rounds > 1 or args.eval_round:
        setting_tag += f"_{args.rounds}rounds" + ("_eval" if args.eval_round else "")
    run_folder_name = f"{date_str}_{setting_tag}_agemem_training_results"
    run_output_dir = os.path.join(root_output_dir, run_folder_name)

    logger.info(f"Loaded {len(tasks)} task(s). Output: {run_output_dir}")
    if inherited_done:
        # Record everything finished before this run, so a later --continue_from
        # this folder alone skips the whole history.
        os.makedirs(run_output_dir, exist_ok=True)
        with open(os.path.join(run_output_dir, INHERITED_DONE_FILE), "w", encoding="utf-8") as f:
            json.dump(sorted(inherited_done), f)

    source_data_dir = os.path.abspath("./examples")

    # Create ServerManager for two persistent servers
    server_manager = None
    if args.ssh_host:
        server_manager = ServerManager(
            ssh_host=args.ssh_host,
            ssh_port=args.ssh_port,
            vllm_model_path=args.vllm_model_path,
            trainer_model_path=args.trainer_model_path,
            served_model_name=args.served_model_name,
            max_model_len=args.max_model_len,
            resume_adapter=args.resume_adapter,
            keep_local_every=args.keep_local_adapters_every,
        )
        logger.info(
            f"ServerManager: {args.ssh_host}:{args.ssh_port}, "
            f"vllm={args.vllm_model_path}, trainer={args.trainer_model_path}, "
            f"served_as={args.served_model_name}"
        )

    # Set environment for the two separate tunnels
    if args.ssh_host:
        os.environ.setdefault("VLLM_API_BASE", "http://localhost:8000")
        os.environ.setdefault("LOCAL_TRAIN_BASE", "http://localhost:8001")
        os.environ.setdefault("VLLM_MAX_MODEL_LEN", str(args.max_model_len))

    split_train = None
    if args.split_train:
        try:
            split_train = tuple(int(x) for x in args.split_train.split(","))
        except ValueError:
            parser.error("--split_train needs three whole numbers, e.g. 8,8,16")
        if len(split_train) != 3 or min(split_train) < 0:
            parser.error("--split_train needs three non-negative numbers: stage 1,2,3")
        if args.max_train_steps and sum(split_train) > args.max_train_steps:
            parser.error(f"--split_train totals {sum(split_train)}, more than --max_train_steps "
                         f"{args.max_train_steps}")
        logger.info(f"--split_train: memory={split_train[0]}, plan={split_train[1]}, solve={split_train[2]}, "
                    f"other={max(0, (args.max_train_steps or 0) - sum(split_train))}")

    run_grpo_training_loop(
        tasks=tasks,
        source_data_dir=source_data_dir,
        num_rollouts_K=args.num_rollouts,
        model=args.model,
        output_dir=run_output_dir,
        max_stage1_steps=args.max_stage1_steps,
        max_stage2_steps=args.max_stage2_steps,
        max_stage3_steps=args.max_stage3_steps,
        use_stage2=args.stage2,
        use_plan=not args.no_plan,
        plan_steps=args.max_plan_steps,
        check_result=not args.no_result_check,
        clear_before_solve=not args.keep_context,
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
        temperature=args.temperature,
        server_manager=server_manager,
        sigma_floor=args.sigma_floor,
        max_train_steps=args.max_train_steps,
        max_train_prompt_chars=args.max_train_prompt_chars,
        split_train=split_train,
        train_on_all_failed=args.train_on_all_failed,
        train_on_all_correct=args.train_on_all_correct,
        step_offset=step_offset,
        freeze_memory=args.freeze_memory,
        adv_norm=args.adv_norm,
        dual_clip_c=args.dual_clip_c,
        base_model_name=base_model_name,
    )


if __name__ == "__main__":
    main()
