#!/usr/bin/env python3
"""
Persistent LoRA Trainer Server (GPU 1)

Runs on CUDA_VISIBLE_DEVICES=1, port 8001 alongside the vLLM inference server
on GPU 0, port 8000. Keeps the model, LoRA adapter, and optimizer in memory
for the entire training run.

Endpoints:
  POST /v1/train          — start a training job (returns job_id immediately)
  GET  /v1/train_status   — poll job progress
  POST /v1/save_checkpoint — save LoRA adapter to disk
  POST /v1/load_checkpoint — load LoRA adapter from disk
  GET  /health             — health check

Usage (on the remote GPU machine):
    CUDA_VISIBLE_DEVICES=1 python3 local_server.py \
        --model_path Qwen/Qwen3.8-27B --port 8001 \
        --checkpoint_dir /workspace/checkpoints

With an existing adapter to resume from:
    CUDA_VISIBLE_DEVICES=1 python3 local_server.py \
        --model_path Qwen/Qwen3.8-27B --port 8001 \
        --checkpoint_dir /workspace/checkpoints \
        --resume_adapter /workspace/checkpoints/step_5_bq097
"""

import argparse
import gc
import json
import logging
import os
import time
import uuid
import threading
from typing import List, Dict, Any, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("trainer_server")

app = Flask(__name__)

# Global state
model = None
tokenizer = None
device = None
optimizer = None
lora_config = None
checkpoint_dir = None
model_lock = threading.Lock()

# Job tracking
_current_job = None
_job_lock = threading.Lock()

# Per-job stat accumulator (written by compute_response_token_log_probs)
_job_max_seq_tokens = 0


def _log_vram(label: str):
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info(f"[VRAM {label}] allocated={alloc:.2f}GB reserved={reserved:.2f}GB total={total:.2f}GB free={total-alloc:.2f}GB")


def _flush_vram():
    gc.collect()
    torch.cuda.empty_cache()


def load_model(model_path: str, lora_rank: int = 16, lora_alpha: int = 32,
               resume_adapter: Optional[str] = None, lr: float = 1e-5,
               dtype_name: str = "fp16"):
    global model, tokenizer, device, lora_config, optimizer

    # bf16 has fp32's range: fp16 (max 65504) can overflow on Qwen's activation
    # outliers, which showed up as huge, one-step KL values and a growing
    # vLLM <-> trainer log-prob gap. vLLM serves this model in bf16 as well.
    compute_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading model from {model_path} on {device} (bitsandbytes nf4, compute {dtype_name})")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=bnb_config,
        dtype=compute_dtype,
    )
    model.config.use_cache = False

    if resume_adapter and os.path.exists(resume_adapter):
        logger.info(f"Resuming from existing adapter: {resume_adapter}")
        model = PeftModel.from_pretrained(model, resume_adapter, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    model.eval()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)

    logger.info(f"Model loaded with QLoRA (nf4). Ready for training.")
    _log_vram("after_load")


_TRUNCATION_MARK = "\n[... shortened for training ...]\n"
# With beta == 0 the KL term has no gradient, so the reference (adapter-off)
# pass is only run on every Nth step to keep KL visible as a health metric.
KL_MONITOR_EVERY = 4
# Token-level loss is summed over a step's tokens and divided by this constant
# (Dr. GRPO): no 1/|o| length bias, and long steps don't get huge gradients.
LOSS_TOKEN_NORM = 1024.0


def token_policy_loss(new_tlp, old_tlp, advantage, clip_eps=0.2, dual_clip_c=0.0):
    """Per-token PPO policy loss for one step (Dr. GRPO / DAPO style).

    rho_t = exp(new_t - old_t) for each response token. With clip_eps > 0 the
    surrogate is min(rho_t*A, clip(rho_t, 1-eps, 1+eps)*A). With dual_clip_c > 1
    and A < 0 it is additionally floored at dual_clip_c*A, so a bad token whose
    probability has grown far past the trust region stops dominating the update.

    Returns (loss, stats). loss = -sum_t(surrogate_t) / LOSS_TOKEN_NORM.
    """
    n = min(len(new_tlp), len(old_tlp))
    if n == 0:
        zero = new_tlp.sum() * 0.0
        return zero, {"tokens": 0, "ratio_sum": 0.0, "ratio_max": 0.0,
                      "clipped": 0, "dual_clipped": 0, "neg_over_3x": 0}
    log_ratio = new_tlp[:n] - old_tlp[:n].detach()
    rho = torch.exp(log_ratio)
    adv = torch.as_tensor(advantage, dtype=rho.dtype, device=rho.device)
    surrogate = rho * adv
    clipped = torch.zeros_like(rho, dtype=torch.bool)
    dual_clipped = torch.zeros_like(rho, dtype=torch.bool)
    if clip_eps > 0:
        clipped_term = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        clipped = clipped_term < surrogate
        surrogate = torch.min(surrogate, clipped_term)
        if dual_clip_c > 1.0 and advantage < 0:
            floor = dual_clip_c * adv
            dual_clipped = surrogate < floor
            surrogate = torch.max(surrogate, floor)
    loss = -surrogate.sum() / LOSS_TOKEN_NORM
    with torch.no_grad():
        stats = {
            "tokens": n,
            "ratio_sum": float(rho.sum()),
            "ratio_max": float(rho.max()),
            "clipped": int(clipped.sum()),
            "dual_clipped": int(dual_clipped.sum()),
            # Tokens dual-clip (c=3) would act on, counted even when it is off
            "neg_over_3x": int((rho > 3.0).sum()) if advantage < 0 else 0,
        }
    return loss, stats


def _truncate_messages(messages: List[Dict[str, str]], response_text: str,
                       max_seq_len: int) -> List[Dict[str, str]]:
    """Fit a step's context into ``max_seq_len``.

    Keeps the system message and the most recent turn, and drops the oldest turns
    in between until the estimate fits. The most recent turn is never dropped —
    the chat template needs a user message, and it is the observation the response
    was written for. If that turn alone is too long, its text is shortened in the
    middle (head and tail kept).
    """
    if len(messages) <= 1:
        return messages

    def est(text: str) -> int:
        return len(text) // 3

    sys_msg = messages[0]
    overhead = 200
    budget = max_seq_len - est(sys_msg.get("content", "")) - est(response_text) - overhead

    turns = list(messages[1:])
    total = sum(est(t.get("content", "")) for t in turns)
    while len(turns) > 1 and total > budget:
        dropped = turns.pop(0)
        total -= est(dropped.get("content", ""))

    last = turns[-1]
    last_text = last.get("content", "")
    if est(last_text) > budget:
        keep_chars = max(600, budget * 3) - len(_TRUNCATION_MARK)
        head = max(300, keep_chars // 2)
        tail = max(300, keep_chars - head)
        if head + tail < len(last_text):
            last = dict(last)
            last["content"] = last_text[:head] + _TRUNCATION_MARK + last_text[-tail:]
            turns[-1] = last

    return [sys_msg] + turns


def compute_response_token_log_probs(
    messages: List[Dict[str, str]],
    response_text: str,
    max_seq_len: int = 32768,
    enable_grad: bool = False,
) -> torch.Tensor:
    """Compute per-token log probs for the response span.

    Returns a 1-D tensor of per-token log probs (negative values).

    Memory optimisation: only the response-span hidden states are projected
    through lm_head, so the (seq_len × vocab_size) logit tensor is never
    fully materialised.
    """
    global _job_max_seq_tokens

    truncated = _truncate_messages(messages, response_text, max_seq_len)

    context_text = tokenizer.apply_chat_template(
        truncated, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = context_text + response_text

    context_ids = tokenizer.encode(context_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    # Safety hard-truncate: drop OLDEST context tokens after the system
    # message, preserving recent turns and the generation prompt.
    if len(full_ids) > max_seq_len:
        resp_ids = tokenizer.encode(response_text, add_special_tokens=False)
        excess = len(full_ids) - max_seq_len
        sys_content = truncated[0].get("content", "")
        sys_tok_est = len(tokenizer.encode(sys_content, add_special_tokens=False)) + 20
        drop_start = min(sys_tok_est, len(context_ids))
        drop_end = min(drop_start + excess, len(context_ids))
        context_ids = context_ids[:drop_start] + context_ids[drop_end:]
        full_ids = context_ids + resp_ids
        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]

    seq_len = len(full_ids)
    _job_max_seq_tokens = max(_job_max_seq_tokens, seq_len)

    resp_boundary = len(context_ids)
    if resp_boundary >= seq_len:
        return torch.zeros(0, device=device)

    input_ids = torch.tensor([full_ids], device=device)

    ctx = torch.enable_grad() if enable_grad else torch.no_grad()
    with ctx:
        causal_lm = model.base_model.model
        transformer_out = causal_lm.model(input_ids=input_ids, use_cache=False)
        all_hidden = transformer_out[0]

        pred_start = max(0, resp_boundary - 1)
        pred_hidden = all_hidden[:, pred_start:seq_len - 1, :].contiguous()
        del all_hidden, transformer_out

        pred_logits = causal_lm.lm_head(pred_hidden)
        del pred_hidden

    labels = input_ids[0, pred_start + 1:seq_len]
    logits_f32 = pred_logits[0].float()
    del pred_logits, input_ids

    nll = F.cross_entropy(logits_f32, labels, reduction='none')
    del logits_f32, labels

    return -nll


def _run_training_job(job: Dict[str, Any]):
    """Background worker for a training job."""
    experience = job["experience"]
    beta = job["beta"]
    clip_eps = job["clip_eps"]
    dual_clip_c = job.get("dual_clip_c", 0.0)
    lr = job["learning_rate"]
    grad_accum = job["gradient_accumulation_steps"]
    max_seq_len = job["max_seq_len"]
    checkpoint_every = job["checkpoint_every"]
    total_steps = len(experience)

    try:
        _run_training_inner(job, experience, beta, clip_eps, dual_clip_c, lr, grad_accum,
                            max_seq_len, checkpoint_every, total_steps)
    except torch.cuda.OutOfMemoryError as e:
        logger.error(f"CUDA OOM during training: {e}")
        _log_vram("OOM")
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        _flush_vram()
        with _job_lock:
            job["status"] = "failed"
            job["error"] = f"CUDA_OOM: {e}"
    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        _flush_vram()
        with _job_lock:
            job["status"] = "failed"
            job["error"] = str(e)


def _run_training_inner(job, experience, beta, clip_eps, dual_clip_c, lr, grad_accum,
                        max_seq_len, checkpoint_every, total_steps):
    global _job_max_seq_tokens
    _job_max_seq_tokens = 0

    for pg in optimizer.param_groups:
        pg["lr"] = lr

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    logger.info(f"Training job {job['job_id']}: {total_steps} steps "
                f"(beta={beta}, clip_eps={clip_eps}, dual_clip_c={dual_clip_c}, lr={lr}, "
                f"max_seq_len={max_seq_len}, ratio=per-token)")

    with model_lock:
        # Phase 1: Compute old log-probs and ref log-probs (no grad, eval mode)
        model.eval()
        with _job_lock:
            job["phase"] = "computing_baselines"

        old_token_lps = []
        ref_token_lps = []
        vllm_logprob_gaps = []
        baseline_skipped = set()
        baseline_errors = set()

        for i, step in enumerate(experience):
            msgs = step["messages"]
            resp = step["response"]

            try:
                old_tlp = compute_response_token_log_probs(msgs, resp, max_seq_len, enable_grad=False)
                old_token_lps.append(old_tlp.detach())

                vllm_lp = step.get("old_logprob", None)
                if vllm_lp is not None:
                    trainer_seq_lp = old_tlp.sum().item()
                    gap = abs(trainer_seq_lp - vllm_lp) / max(1, len(old_tlp))
                    vllm_logprob_gaps.append(gap)

                if beta > 0 or i % KL_MONITOR_EVERY == 0:
                    with model.disable_adapter():
                        ref_tlp = compute_response_token_log_probs(msgs, resp, max_seq_len, enable_grad=False)
                    ref_token_lps.append(ref_tlp.detach())
                else:
                    ref_token_lps.append(None)
            except torch.cuda.OutOfMemoryError:
                logger.warning(f"OOM on baseline step {i}, will skip in training pass too")
                baseline_skipped.add(i)
                del old_token_lps[i:], ref_token_lps[i:]
                old_token_lps.append(None)
                ref_token_lps.append(None)
                _flush_vram()
                with _job_lock:
                    job["baseline_progress"] = i + 1
                continue
            except Exception as e:
                # e.g. a chat-template error on one malformed step: skip it, keep the job
                logger.warning(f"Baseline step {i} failed ({type(e).__name__}: {e}); skipping this step")
                baseline_skipped.add(i)
                baseline_errors.add(i)
                del old_token_lps[i:], ref_token_lps[i:]
                old_token_lps.append(None)
                ref_token_lps.append(None)
                _flush_vram()
                with _job_lock:
                    job["baseline_progress"] = i + 1
                continue

            _flush_vram()

            with _job_lock:
                job["baseline_progress"] = i + 1

        mean_gap = sum(vllm_logprob_gaps) / max(1, len(vllm_logprob_gaps)) if vllm_logprob_gaps else 0.0
        max_gap = max(vllm_logprob_gaps) if vllm_logprob_gaps else 0.0
        logger.info(f"Baseline pass done. vLLM log-prob gap: mean={mean_gap:.4f}, max={max_gap:.4f} nats/token"
                    f" | baseline_skipped_oom={len(baseline_skipped)}")

        # Phase 2: Training forward+backward
        model.train()
        with _job_lock:
            job["phase"] = "training"
        _log_vram("before_training")

        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_kl = 0.0
        kl_steps = 0
        total_ratio = 0.0
        max_ratio = 0.0
        total_tokens = 0
        total_clipped = 0
        total_dual_clipped = 0
        total_neg_over_3x = 0
        steps_processed = 0
        steps_skipped_oom = 0
        steps_skipped_error = 0
        optimizer_steps_done = 0

        for i, step in enumerate(experience):
            if i in baseline_skipped:
                if i in baseline_errors:
                    logger.info(f"Skipping training step {i} (error in baseline)")
                    steps_skipped_error += 1
                else:
                    logger.info(f"Skipping training step {i} (OOM in baseline)")
                    steps_skipped_oom += 1
                continue

            try:
                advantage = step["advantage"]

                new_tlp = compute_response_token_log_probs(
                    step["messages"], step["response"], max_seq_len, enable_grad=True
                )

                old_tlp = old_token_lps[i]
                ref_tlp = ref_token_lps[i]

                policy_loss, tok_stats = token_policy_loss(
                    new_tlp, old_tlp, advantage, clip_eps=clip_eps, dual_clip_c=dual_clip_c,
                )

                kl_measured = ref_tlp is not None and min(len(ref_tlp), len(new_tlp)) > 0
                if kl_measured:
                    min_len = min(len(ref_tlp), len(new_tlp))
                    diff = ref_tlp[:min_len] - new_tlp[:min_len]
                    kl = (torch.exp(diff) - diff - 1.0).mean()
                    if beta == 0:
                        kl = kl.detach()  # monitoring only
                else:
                    kl = torch.tensor(0.0, device=device)

                loss = policy_loss + beta * kl

                scaled_loss = loss / grad_accum
                scaled_loss.backward()

                total_loss += loss.item()
                if kl_measured:
                    total_kl += kl.item()
                    kl_steps += 1
                total_tokens += tok_stats["tokens"]
                total_ratio += tok_stats["ratio_sum"]
                max_ratio = max(max_ratio, tok_stats["ratio_max"])
                total_clipped += tok_stats["clipped"]
                total_dual_clipped += tok_stats["dual_clipped"]
                total_neg_over_3x += tok_stats["neg_over_3x"]
                steps_processed += 1

                del new_tlp, policy_loss, kl, loss, scaled_loss

            except torch.cuda.OutOfMemoryError:
                logger.warning(f"OOM on training step {i}, skipping")
                optimizer.zero_grad(set_to_none=True)
                _flush_vram()
                steps_skipped_oom += 1
                continue
            except Exception as e:
                # Gradients may be partly written for this step; drop the current
                # accumulation group rather than apply a corrupted update.
                logger.warning(f"Training step {i} failed ({type(e).__name__}: {e}); skipping this step")
                optimizer.zero_grad(set_to_none=True)
                _flush_vram()
                steps_skipped_error += 1
                continue

            if (steps_processed) % grad_accum == 0 and steps_processed > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps_done += 1
                _flush_vram()
                avg_loss = total_loss / steps_processed
                logger.info(
                    f"Step {i+1}/{total_steps} | loss={avg_loss:.4f} | "
                    f"kl={total_kl/max(kl_steps, 1):.4f} | "
                    f"mean_rho={total_ratio/max(total_tokens, 1):.4f} | "
                    f"max_rho={max_ratio:.4f} | "
                    f"clipped={total_clipped/max(total_tokens, 1):.2%} | "
                    f"dual_clipped={total_dual_clipped/max(total_tokens, 1):.2%} | "
                    f"neg_over_3x={total_neg_over_3x}"
                )

                # Periodic checkpoint
                if checkpoint_every > 0 and optimizer_steps_done % checkpoint_every == 0:
                    _save_checkpoint_internal(f"optim_step_{optimizer_steps_done}")

            if i == 0:
                _log_vram("after_first_training_step")

            with _job_lock:
                job["train_progress"] = i + 1

        # Final optimizer step for remainder
        if steps_processed % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps_done += 1

        _flush_vram()
        model.eval()
        _log_vram("after_training_complete")

        # Save final checkpoint
        _save_checkpoint_internal("auto_latest")

    peak_mem_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    logger.info(f"Job stats: max_seq_tokens={_job_max_seq_tokens}, peak_gpu_mem={peak_mem_gb:.2f}GB")

    result = {
        "loss": total_loss / max(steps_processed, 1),
        "mean_kl": total_kl / max(kl_steps, 1),
        "mean_ratio": total_ratio / max(total_tokens, 1),
        "max_ratio": max_ratio,
        "ratio_level": "token",
        "clip_frac": total_clipped / max(total_tokens, 1),
        "dual_clip_frac": total_dual_clipped / max(total_tokens, 1),
        "dual_clip_c": dual_clip_c,
        "neg_over_3x_tokens": total_neg_over_3x,
        "total_tokens": total_tokens,
        "steps_processed": steps_processed,
        "steps_skipped_oom": steps_skipped_oom,
        "steps_skipped_error": steps_skipped_error,
        "optimizer_steps": optimizer_steps_done,
        "vllm_logprob_gap_mean": mean_gap,
        "vllm_logprob_gap_max": max_gap,
        "beta": beta,
        "learning_rate": lr,
        "max_seq_tokens": _job_max_seq_tokens,
        "peak_gpu_memory_gb": round(peak_mem_gb, 2),
    }
    logger.info(f"Training complete: {result}")

    if steps_processed == 0:
        # Nothing was learned: report a failure so the client does not hand off an
        # unchanged adapter as if it were a new one.
        with _job_lock:
            job["status"] = "failed"
            job["error"] = (f"no steps could be trained "
                            f"(skipped_oom={steps_skipped_oom}, skipped_error={steps_skipped_error})")
            job["result"] = result
        return

    with _job_lock:
        job["status"] = "completed"
        job["result"] = result


def _save_checkpoint_internal(name: str):
    save_path = os.path.join(checkpoint_dir, name)
    try:
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        logger.info(f"LoRA checkpoint saved to {save_path}")
    except Exception as e:
        logger.error(f"Checkpoint save failed: {e}")


@app.route("/v1/train", methods=["POST"])
def train_endpoint():
    global _current_job
    data = request.json

    with _job_lock:
        if _current_job and _current_job.get("status") == "running":
            return jsonify({"error": "A training job is already running",
                            "job_id": _current_job["job_id"]}), 409

    experience = data.get("experience", [])
    if not experience:
        return jsonify({"error": "empty experience buffer"}), 400

    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "status": "running",
        "phase": "starting",
        "total_steps": len(experience),
        "baseline_progress": 0,
        "train_progress": 0,
        "result": None,
        "error": None,
        "experience": experience,
        "beta": data.get("beta", 0.1),
        "clip_eps": data.get("clip_eps", 0.0),
        "dual_clip_c": data.get("dual_clip_c", 0.0),
        "learning_rate": data.get("learning_rate", 1e-5),
        "gradient_accumulation_steps": data.get("gradient_accumulation_steps", 4),
        "max_seq_len": data.get("max_seq_len", 32768),
        "checkpoint_every": data.get("checkpoint_every", 5),
    }

    with _job_lock:
        _current_job = job

    thread = threading.Thread(target=_run_training_job, args=(job,), daemon=True)
    thread.start()

    return jsonify({"job_id": job_id, "status": "running", "total_steps": len(experience)})


@app.route("/v1/train_status", methods=["GET"])
def train_status():
    job_id = request.args.get("job_id")
    with _job_lock:
        if _current_job is None:
            return jsonify({"error": "no training job"}), 404
        if job_id and _current_job["job_id"] != job_id:
            return jsonify({"error": f"job {job_id} not found"}), 404
        return jsonify({
            "job_id": _current_job["job_id"],
            "status": _current_job["status"],
            "phase": _current_job.get("phase", "unknown"),
            "total_steps": _current_job["total_steps"],
            "baseline_progress": _current_job.get("baseline_progress", 0),
            "train_progress": _current_job.get("train_progress", 0),
            "result": _current_job.get("result"),
            "error": _current_job.get("error"),
        })


def _patch_adapter_for_vllm(src_dir: str, dst_dir: str) -> int:
    """Rewrite PEFT adapter keys for vLLM's multimodal wrapper.

    Returns the number of keys renamed. Raises ValueError if zero keys
    contained the expected pattern.
    """
    import shutil
    import safetensors.torch as st

    os.makedirs(dst_dir, exist_ok=True)
    weights_src = os.path.join(src_dir, "adapter_model.safetensors")
    config_src = os.path.join(src_dir, "adapter_config.json")

    tensors = st.load_file(weights_src)
    renamed = 0
    new_tensors = {}
    for key, value in tensors.items():
        new_key = key.replace(
            "base_model.model.model.", "base_model.model.language_model.model."
        )
        if new_key != key:
            renamed += 1
        new_tensors[new_key] = value

    if renamed == 0:
        raise ValueError(
            f"Zero keys renamed in {weights_src} — adapter may already be "
            f"patched or has unexpected key format"
        )

    st.save_file(new_tensors, os.path.join(dst_dir, "adapter_model.safetensors"))
    if os.path.exists(config_src):
        shutil.copy2(config_src, os.path.join(dst_dir, "adapter_config.json"))
    logger.info(f"Patched adapter keys: {src_dir} -> {dst_dir} ({renamed}/{len(new_tensors)} keys renamed)")
    return renamed


@app.route("/v1/save_checkpoint", methods=["POST"])
def save_checkpoint():
    data = request.json or {}
    name = data.get("checkpoint_name", "latest")
    patch_for_vllm = data.get("patch_for_vllm", False)

    save_path = os.path.join(checkpoint_dir, name)
    os.makedirs(save_path, exist_ok=True)

    with model_lock:
        model.save_pretrained(save_path)
    logger.info(f"LoRA checkpoint saved to {save_path}")

    result = {"status": "saved", "path": save_path}

    if patch_for_vllm:
        patched_path = os.path.join(checkpoint_dir, f"{name}_vllm")
        try:
            renamed = _patch_adapter_for_vllm(save_path, patched_path)
            result["patched_path"] = patched_path
            result["keys_renamed"] = renamed
        except Exception as e:
            logger.error(f"vLLM adapter patching failed: {e}")
            return jsonify({"error": f"patch failed: {e}", "path": save_path}), 500

    return jsonify(result)


@app.route("/v1/load_checkpoint", methods=["POST"])
def load_checkpoint():
    global model, optimizer
    data = request.json or {}
    name = data.get("checkpoint_name", "latest")
    load_path = data.get("path") or os.path.join(checkpoint_dir, name)

    if not os.path.exists(load_path):
        return jsonify({"error": f"checkpoint not found: {load_path}"}), 404

    with model_lock:
        model.load_adapter(load_path, adapter_name="default")
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=optimizer.param_groups[0]["lr"])

    logger.info(f"LoRA checkpoint loaded from {load_path}")
    return jsonify({"status": "loaded", "path": load_path})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "loaded" if model is not None else "not_loaded"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Persistent LoRA Trainer Server")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--checkpoint_dir", type=str, default="/workspace/checkpoints")
    parser.add_argument("--resume_adapter", type=str, default=None,
                        help="Path to existing LoRA adapter to resume from")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="fp16",
                        help="Compute dtype for the nf4 base model and LoRA (default fp16, matching the current training run; bf16 avoids fp16 overflow)")
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    load_model(args.model_path, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
               resume_adapter=args.resume_adapter, lr=args.learning_rate,
               dtype_name=args.dtype)
    app.run(host=args.host, port=args.port, threaded=True)
