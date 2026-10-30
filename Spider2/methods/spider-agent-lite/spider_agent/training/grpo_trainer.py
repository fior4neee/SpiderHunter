"""
GRPO Training Client

Sends collected rollout experience to the persistent trainer server (GPU 1,
port 8001) for real PyTorch weight updates. The server keeps the model,
LoRA adapter, and optimizer in memory for the whole run.

Training job lifecycle:
  1. POST /v1/train  — submits the experience buffer; returns a job_id immediately.
  2. GET  /v1/train_status?job_id=...  — polled by the client for progress.
  3. The server runs three phases per job:
     a. Baseline pass (no-grad, eval mode): recomputes old log-probs under
        π_θ_old using the trainer's own model, and ref log-probs under π_ref
        (base model with LoRA disabled). vLLM's rollout log-prob is kept only
        as a monitoring signal (the per-token gap is logged).
     b. Training pass: for each step, computes new log-probs (with grad),
        importance ratio ρ = exp(new − old), per-token KL against π_ref
        via exp(ref − new) − (ref − new) − 1, and loss = −ρ·A + β·KL.
     c. Checkpoint save at the end and every N optimizer steps.

The connection can drop without losing the update — the job runs to completion
on the server and the client can re-poll /v1/train_status to retrieve results.

Set LOCAL_TRAIN_BASE to the trainer's address (e.g. http://localhost:8001
via SSH tunnel).
"""

import json
import logging
import os
import time
import requests
from typing import List, Dict, Any, Optional

logger = logging.getLogger("spider_agent.grpo_trainer")

POLL_INTERVAL = 10  # seconds between status polls


class GRPOTrainingClient:
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = base_url or os.environ.get(
            "LOCAL_TRAIN_BASE",
            os.environ.get("LOCAL_API_BASE", "http://localhost:8001"),
        )

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("LOCAL_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def train(
        self,
        experience_buffer: List[Dict[str, Any]],
        beta: float = 0.1,
        clip_eps: float = 0.0,
        learning_rate: float = 1e-5,
        dual_clip_c: float = 0.0,
        gradient_accumulation_steps: int = 4,
        max_seq_len: int = 32768,
        checkpoint_every: int = 5,
    ) -> Dict[str, Any]:
        """
        Submit experience buffer and poll until the training job completes.

        Each entry in experience_buffer:
          - messages: list of {"role": str, "content": str}
          - response: str (the model's generated output for this step)
          - advantage: float (A_T, broadcast terminal advantage)
          - old_logprob: float (vLLM's sequence log-prob, used as a monitor only)
        """
        endpoint = f"{self.base_url}/v1/train"
        payload = {
            "experience": experience_buffer,
            "beta": beta,
            "clip_eps": clip_eps,
            "dual_clip_c": dual_clip_c,
            "learning_rate": learning_rate,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_seq_len": max_seq_len,
            "checkpoint_every": checkpoint_every,
        }

        logger.info(
            f"Submitting {len(experience_buffer)} experience steps for GRPO training "
            f"(beta={beta}, lr={learning_rate}, clip_eps={clip_eps}, dual_clip_c={dual_clip_c})"
        )

        resp = requests.post(endpoint, json=payload, headers=self._headers(), timeout=300)
        resp.raise_for_status()
        start_data = resp.json()

        if "error" in start_data:
            return start_data

        job_id = start_data["job_id"]
        total = start_data.get("total_steps", len(experience_buffer))
        logger.info(f"Training job started: {job_id} ({total} steps)")

        # Poll until complete
        status_url = f"{self.base_url}/v1/train_status?job_id={job_id}"
        last_log_step = -1

        while True:
            time.sleep(POLL_INTERVAL)
            try:
                sr = requests.get(status_url, headers=self._headers(), timeout=15)
                sr.raise_for_status()
                status = sr.json()
            except Exception as e:
                logger.warning(f"Status poll failed ({e}), retrying...")
                continue

            phase = status.get("phase", "unknown")
            bp = status.get("baseline_progress", 0)
            tp = status.get("train_progress", 0)
            current_step = tp if phase == "training" else bp

            if current_step > last_log_step:
                logger.info(
                    f"Job {job_id}: phase={phase}, "
                    f"baseline={bp}/{total}, train={tp}/{total}"
                )
                last_log_step = current_step

            job_status = status.get("status", "running")
            if job_status == "completed":
                result = status.get("result", {})
                logger.info(
                    f"GRPO update complete: loss={result.get('loss', 'N/A'):.6f}, "
                    f"mean_kl={result.get('mean_kl', 'N/A'):.6f}, "
                    f"mean_rho={result.get('mean_ratio', 'N/A'):.4f}, "
                    f"max_rho={result.get('max_ratio', 'N/A'):.4f}, "
                    f"vllm_gap={result.get('vllm_logprob_gap_mean', 'N/A'):.4f}, "
                    f"steps={result.get('steps_processed', 0)}, "
                    f"skipped_oom={result.get('steps_skipped_oom', 0)}, "
                    f"skipped_error={result.get('steps_skipped_error', 0)}"
                )
                return result
            elif job_status == "failed":
                error = status.get("error", "unknown error")
                logger.error(f"Training job failed: {error}")
                return {"error": error}

    def save_checkpoint(self, name: str = "latest",
                        patch_for_vllm: bool = False) -> Dict[str, Any]:
        endpoint = f"{self.base_url}/v1/save_checkpoint"
        payload = {"checkpoint_name": name, "patch_for_vllm": patch_for_vllm}
        resp = requests.post(
            endpoint,
            json=payload,
            headers=self._headers(),
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
        if result.get("error"):
            raise RuntimeError(f"save_checkpoint({name}): {result['error']}")
        logger.info(f"Server checkpoint saved: {result}")
        return result

    def load_checkpoint(self, name: str = "latest", path: str = None) -> Dict[str, Any]:
        endpoint = f"{self.base_url}/v1/load_checkpoint"
        payload = {"checkpoint_name": name}
        if path:
            payload["path"] = path
        resp = requests.post(
            endpoint,
            json=payload,
            headers=self._headers(),
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
        logger.info(f"Server checkpoint loaded: {result}")
        return result
