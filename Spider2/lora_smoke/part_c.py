"""Part C: Train a LoRA on bnb-4bit (GPU 1), hot-load into INT4 vLLM (GPU 0).
Measure log-prob improvement on both sides."""

import os, sys, json, gc, time, subprocess, shutil
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

BASE_MODEL = "Qwen/Qwen3.8-27B"
INT4_MODEL = "cyankiwi/Qwen3.8-27B-AWQ-INT4"
OUT_DIR = "/workspace/lora_smoke"
ADAPTER_DIR = os.path.join(OUT_DIR, "adapter_c")
PORT = 8001
LR = 1e-4
STEPS = 20

# ── Fixed prompt + response ──────────────────────────────────────────────
# Use the same prompt from the smoke test, but we'll train on the response portion
with open(os.path.join(OUT_DIR, "run_b_step7b_logprobs.json")) as f:
    ref_data = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

PROMPT_TEXT = ref_data["prompt"]
# Full sequence token IDs from the reference
ALL_TOKEN_IDS = ref_data["token_ids"]  # 222 tokens

# Response starts at index 70 (after <|im_start|>assistant\n)
# We'll use the full tokenized sequence for training but only compute loss on response tokens
RESPONSE_START = 70  # first response token index
print(f"Full sequence: {len(ALL_TOKEN_IDS)} tokens")
print(f"Response tokens: {len(ALL_TOKEN_IDS) - RESPONSE_START} tokens (indices {RESPONSE_START}..{len(ALL_TOKEN_IDS)-1})")

# For training: use just the first ~170 tokens (prompt + 100 response tokens)
# to match the user's request of "100-token response"
TRAIN_END = RESPONSE_START + 100  # index 170
train_ids = ALL_TOKEN_IDS[:TRAIN_END]
print(f"Training sequence: {len(train_ids)} tokens ({RESPONSE_START} prompt + {TRAIN_END - RESPONSE_START} response)")

# ── Load Part A results for baseline gap on response tokens ──────────────
with open(os.path.join(OUT_DIR, "part_a_results.json")) as f:
    part_a = json.load(f)

# part_a logprobs are aligned: lp[i] = log P(token[i+1] | token[0..i])
# Response tokens are at indices 70..221 in the token sequence
# So logprob for predicting token[70] is at index 69 in the aligned arrays
# Response logprobs: indices 69..220 in part_a arrays (predicting tokens 70..221)
resp_start_lp = RESPONSE_START - 1  # 69
resp_end_lp = len(ALL_TOKEN_IDS) - 1  # 221

tf_bf16_resp = part_a["tf_bf16"][resp_start_lp:resp_end_lp]
tf_bnb4_resp = part_a["tf_bnb4"][resp_start_lp:resp_end_lp]
vllm_bf16_resp = part_a["vllm_bf16_aligned"][resp_start_lp:resp_end_lp]
vllm_int4_resp = part_a["vllm_int4_aligned"][resp_start_lp:resp_end_lp]

import numpy as np
def gap_stats(a, b, label):
    a, b = np.array(a), np.array(b)
    mask = (a != 0) & (b != 0)  # skip zeros (vLLM None positions)
    d = np.abs(a[mask] - b[mask])
    return {"label": label, "mean": float(d.mean()), "median": float(np.median(d)),
            "max": float(d.max()), "n": int(mask.sum())}

print("\n" + "="*60)
print("Part A gap on RESPONSE TOKENS ONLY")
print("="*60)
gaps = [
    gap_stats(tf_bnb4_resp, tf_bf16_resp, "TF-bnb4 vs TF-bf16"),
    gap_stats(tf_bnb4_resp, vllm_int4_resp, "TF-bnb4 vs vLLM-INT4"),
    gap_stats(vllm_int4_resp, vllm_bf16_resp, "vLLM-INT4 vs vLLM-bf16"),
    gap_stats(tf_bf16_resp, vllm_bf16_resp, "TF-bf16 vs vLLM-bf16"),
]
for g in gaps:
    print(f"  {g['label']:30s}  mean={g['mean']:.4f}  median={g['median']:.4f}  max={g['max']:.3f}  (n={g['n']})")

# ── B: Load model with bnb 4-bit ─────────────────────────────────────────
print("\n" + "="*60)
print("Loading base model (bnb 4-bit) on GPU 1")
print("="*60)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
model.eval()
print(f"Model loaded. GPU memory: {torch.cuda.memory_allocated()/1e9:.1f} GB")

# ── Score BEFORE training (base model, no adapter) ───────────────────────
print("\n" + "="*60)
print("Scoring training sequence BEFORE adapter (bnb base)")
print("="*60)

input_ids = torch.tensor([train_ids], device=model.device)
with torch.no_grad():
    logits = model(input_ids).logits  # [1, seq_len, vocab]

log_probs = torch.log_softmax(logits[0], dim=-1)
# lp[i] = log P(token[i+1] | token[0..i])
target_ids = torch.tensor(train_ids[1:], device=log_probs.device)
token_lps = log_probs[:-1].gather(1, target_ids.unsqueeze(1)).squeeze(1)

# Response log-probs: predicting tokens at indices 70..169 (100 tokens)
# That's token_lps[69:169]
resp_lps_before = token_lps[RESPONSE_START-1:TRAIN_END-1].detach().cpu().tolist()
sum_lp_before = sum(resp_lps_before)
mean_lp_before = sum_lp_before / len(resp_lps_before)
print(f"Response log-prob sum (100 tokens): {sum_lp_before:.4f}")
print(f"Response log-prob mean: {mean_lp_before:.4f}")

del logits, log_probs, token_lps
torch.cuda.empty_cache()

# ── Attach LoRA and train ────────────────────────────────────────────────
print("\n" + "="*60)
print(f"Attaching LoRA and training for {STEPS} steps at lr={LR}")
print("="*60)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

model.train()
model.gradient_checkpointing_enable()
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR,
)

# Build labels: mask prompt tokens with -100
labels = torch.tensor([train_ids], device=model.device)
labels[0, :RESPONSE_START] = -100  # only compute loss on response tokens

losses = []
for step in range(1, STEPS + 1):
    optimizer.zero_grad()
    out = model(input_ids=input_ids, labels=labels)
    loss = out.loss
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if step % 5 == 0 or step == 1:
        print(f"  Step {step:3d}: loss = {loss.item():.4f}")

print(f"Final loss: {losses[-1]:.4f} (started at {losses[0]:.4f})")

# ── Score AFTER training (with adapter) ──────────────────────────────────
print("\n" + "="*60)
print("Scoring training sequence AFTER adapter (bnb + LoRA)")
print("="*60)

model.eval()
with torch.no_grad():
    logits = model(input_ids=input_ids).logits

log_probs = torch.log_softmax(logits[0], dim=-1)
target_ids = torch.tensor(train_ids[1:], device=log_probs.device)
token_lps = log_probs[:-1].gather(1, target_ids.unsqueeze(1)).squeeze(1)

resp_lps_after = token_lps[RESPONSE_START-1:TRAIN_END-1].detach().cpu().tolist()
sum_lp_after = sum(resp_lps_after)
mean_lp_after = sum_lp_after / len(resp_lps_after)
print(f"Response log-prob sum (100 tokens): {sum_lp_after:.4f}")
print(f"Response log-prob mean: {mean_lp_after:.4f}")
print(f"Improvement (trainer): {sum_lp_after - sum_lp_before:+.4f} sum, {mean_lp_after - mean_lp_before:+.4f} mean")

trainer_improvement = sum_lp_after - sum_lp_before

# ── Save adapter ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("Saving adapter")
print("="*60)

if os.path.exists(ADAPTER_DIR):
    shutil.rmtree(ADAPTER_DIR)
model.save_pretrained(ADAPTER_DIR)
print(f"Saved to {ADAPTER_DIR}")

# ── Patch adapter keys for vLLM multimodal model ────────────────────────
# PEFT saves: base_model.model.model.layers.X.self_attn.*
# vLLM multimodal expects: base_model.model.language_model.model.layers.X.*
import safetensors.torch as sft

adapter_file = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")
state = sft.load_file(adapter_file)
new_state = {}
patched = 0
for k, v in state.items():
    if k.startswith("base_model.model.model."):
        new_k = k.replace("base_model.model.model.", "base_model.model.language_model.model.", 1)
        new_state[new_k] = v
        patched += 1
    else:
        new_state[k] = v
print(f"Patched {patched} keys (model. -> language_model.model.)")
sft.save_file(new_state, adapter_file)

# Also patch adapter_config.json target_model_name
config_file = os.path.join(ADAPTER_DIR, "adapter_config.json")
with open(config_file) as f:
    cfg = json.load(f)
# Don't need to change base_model_name_or_path — vLLM resolves by the served model

# Free trainer GPU memory
del model, optimizer, logits, log_probs, token_lps, input_ids, labels
gc.collect()
torch.cuda.empty_cache()
print(f"GPU memory after cleanup: {torch.cuda.memory_allocated()/1e9:.1f} GB")

# ── Start vLLM on GPU 0 ─────────────────────────────────────────────────
print("\n" + "="*60)
print("Starting vLLM with INT4 model on GPU 0")
print("="*60)

# Kill any existing vLLM
subprocess.run("pkill -f 'vllm.*api_server' || true", shell=True)
time.sleep(2)

vllm_log = os.path.join(OUT_DIR, "part_c_vllm.log")
vllm_env = os.environ.copy()
vllm_env["CUDA_VISIBLE_DEVICES"] = "0"
vllm_env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"

vllm_proc = subprocess.Popen(
    ["python3", "-m", "vllm.entrypoints.openai.api_server",
     "--model", INT4_MODEL,
     "--dtype", "float16",
     "--max-model-len", "16384",
     "--enable-lora",
     "--max-lora-rank", "16",
     "--port", str(PORT)],
    env=vllm_env,
    stdout=open(vllm_log, "w"),
    stderr=subprocess.STDOUT,
)
print(f"vLLM PID: {vllm_proc.pid}")

# Wait for server
import urllib.request
start_t = time.time()
timeout = 600
while time.time() - start_t < timeout:
    try:
        urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=3)
        break
    except Exception:
        if vllm_proc.poll() is not None:
            print("vLLM exited! Last 30 lines:")
            subprocess.run(["tail", "-30", vllm_log])
            sys.exit(1)
        time.sleep(5)
else:
    print(f"TIMEOUT after {timeout}s")
    subprocess.run(["tail", "-30", vllm_log])
    sys.exit(1)

elapsed = time.time() - start_t
print(f"vLLM ready in {elapsed:.0f}s")

# ── Score on vLLM BEFORE adapter ─────────────────────────────────────────
print("\n" + "="*60)
print("Scoring on vLLM (INT4 base, no adapter)")
print("="*60)

import urllib.request

def vllm_logprobs(token_ids, model_name, lora_name=None, port=PORT):
    """Get per-token logprobs from vLLM for a fixed token sequence."""
    # Decode to text (vLLM doesn't have a token-ids-only completions endpoint
    # that returns logprobs for a fixed sequence easily, so we use the
    # prompt_logprobs trick: send the whole sequence as a prompt and
    # request prompt_logprobs)
    body = {
        "model": lora_name if lora_name else model_name,
        "prompt": token_ids,
        "max_tokens": 0,
        "prompt_logprobs": 1,
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read())

    # prompt_logprobs[i] has the logprob of token[i] given token[0..i-1]
    # position 0 is None (no conditioning)
    prompt_lps = result["choices"][0]["prompt_logprobs"]
    lps = []
    for i, entry in enumerate(prompt_lps):
        if entry is None or len(entry) == 0:
            lps.append(None)
        else:
            # entry is a dict with token_id as key
            tok_str = list(entry.keys())[0]
            lps.append(entry[tok_str]["logprob"])
    return lps

# Score the training-length sequence
vllm_lps_before = vllm_logprobs(train_ids, INT4_MODEL)
# vllm_lps_before[i] = log P(token[i] | token[0..i-1])
# Response token logprobs: indices 70..169
vllm_resp_before = [lp for lp in vllm_lps_before[RESPONSE_START:TRAIN_END] if lp is not None]
vllm_sum_before = sum(vllm_resp_before)
vllm_mean_before = vllm_sum_before / len(vllm_resp_before)
print(f"vLLM response log-prob sum (100 tokens): {vllm_sum_before:.4f}")
print(f"vLLM response log-prob mean: {vllm_mean_before:.4f}")

# ── Hot-load adapter into vLLM ───────────────────────────────────────────
print("\n" + "="*60)
print("Hot-loading adapter into vLLM")
print("="*60)

lora_req = {
    "lora_name": "adapter_c",
    "lora_path": ADAPTER_DIR,
}
req = urllib.request.Request(
    f"http://localhost:{PORT}/v1/load_lora_adapter",
    data=json.dumps(lora_req).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    print(f"Load response: {resp.read().decode()}")

# ── Score on vLLM AFTER adapter ──────────────────────────────────────────
print("\n" + "="*60)
print("Scoring on vLLM (INT4 + adapter_c)")
print("="*60)

vllm_lps_after = vllm_logprobs(train_ids, INT4_MODEL, lora_name="adapter_c")
vllm_resp_after = [lp for lp in vllm_lps_after[RESPONSE_START:TRAIN_END] if lp is not None]
vllm_sum_after = sum(vllm_resp_after)
vllm_mean_after = vllm_sum_after / len(vllm_resp_after)
print(f"vLLM response log-prob sum (100 tokens): {vllm_sum_after:.4f}")
print(f"vLLM response log-prob mean: {vllm_mean_after:.4f}")

vllm_improvement = vllm_sum_after - vllm_sum_before

# ── Final report ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL REPORT")
print("="*60)

print(f"\nTraining: {STEPS} steps, lr={LR}, 100 response tokens")
print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")

print(f"\n{'':30s} {'Sum logprob':>12s} {'Mean logprob':>12s}")
print(f"{'Trainer (bnb) BEFORE':30s} {sum_lp_before:12.4f} {mean_lp_before:12.4f}")
print(f"{'Trainer (bnb) AFTER':30s} {sum_lp_after:12.4f} {mean_lp_after:12.4f}")
print(f"{'Trainer improvement':30s} {trainer_improvement:+12.4f} {trainer_improvement/100:+12.4f}")
print()
print(f"{'vLLM (INT4) BEFORE':30s} {vllm_sum_before:12.4f} {vllm_mean_before:12.4f}")
print(f"{'vLLM (INT4) AFTER':30s} {vllm_sum_after:12.4f} {vllm_mean_after:12.4f}")
print(f"{'vLLM improvement':30s} {vllm_improvement:+12.4f} {vllm_improvement/100:+12.4f}")

transfer_ratio = vllm_improvement / trainer_improvement if trainer_improvement != 0 else float('nan')
print(f"\nTransfer ratio (vLLM / trainer): {transfer_ratio:.4f}")
print(f"Improvement gap: {abs(vllm_improvement - trainer_improvement):.4f} sum ({abs(vllm_improvement - trainer_improvement)/100:.4f} per token)")

print(f"\nPart A gap on response tokens only (from earlier):")
for g in gaps:
    print(f"  {g['label']:30s}  mean={g['mean']:.4f}  median={g['median']:.4f}")

# Save results
results = {
    "training": {"steps": STEPS, "lr": LR, "response_tokens": 100,
                 "loss_start": losses[0], "loss_end": losses[-1], "losses": losses},
    "trainer_before": {"sum": sum_lp_before, "mean": mean_lp_before, "per_token": resp_lps_before},
    "trainer_after": {"sum": sum_lp_after, "mean": mean_lp_after, "per_token": resp_lps_after},
    "trainer_improvement": trainer_improvement,
    "vllm_before": {"sum": vllm_sum_before, "mean": vllm_mean_before,
                    "per_token": [lp for lp in vllm_lps_before[RESPONSE_START:TRAIN_END]]},
    "vllm_after": {"sum": vllm_sum_after, "mean": vllm_mean_after,
                   "per_token": [lp for lp in vllm_lps_after[RESPONSE_START:TRAIN_END]]},
    "vllm_improvement": vllm_improvement,
    "transfer_ratio": transfer_ratio,
    "response_gaps_part_a": gaps,
}
with open(os.path.join(OUT_DIR, "part_c_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {os.path.join(OUT_DIR, 'part_c_results.json')}")

# Cleanup vLLM
print("\nStopping vLLM...")
vllm_proc.terminate()
vllm_proc.wait(timeout=30)
print("Done.")
