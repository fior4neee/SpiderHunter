"""Part C scoring: vLLM side (before/after adapter) + trainer re-score.
Assumes vLLM is running on port 8001 with cyankiwi INT4 model,
and adapter_c is saved at /workspace/lora_smoke/adapter_c."""

import os, sys, json, gc
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3.8-27B"
INT4_MODEL = "cyankiwi/Qwen3.8-27B-AWQ-INT4"
OUT_DIR = "/workspace/lora_smoke"
ADAPTER_DIR = os.path.join(OUT_DIR, "adapter_c")
PORT = 8001

# ── Load reference data ──────────────────────────────────────────────────
with open(os.path.join(OUT_DIR, "run_b_step7b_logprobs.json")) as f:
    ref_data = json.load(f)
ALL_TOKEN_IDS = ref_data["token_ids"]
RESPONSE_START = 70
TRAIN_END = RESPONSE_START + 100  # 170

train_ids = ALL_TOKEN_IDS[:TRAIN_END]
print(f"Scoring {len(train_ids)} tokens ({RESPONSE_START} prompt + {TRAIN_END - RESPONSE_START} response)")

# ── Part A gap on response tokens ────────────────────────────────────────
with open(os.path.join(OUT_DIR, "part_a_results.json")) as f:
    part_a = json.load(f)

resp_start_lp = RESPONSE_START - 1  # 69
resp_end_lp = len(ALL_TOKEN_IDS) - 1  # 221

def gap_stats(a, b, label):
    a, b = np.array(a), np.array(b)
    mask = (a != 0) & (b != 0)
    d = np.abs(a[mask] - b[mask])
    return {"label": label, "mean": float(d.mean()), "median": float(np.median(d)),
            "max": float(d.max()), "n": int(mask.sum())}

tf_bnb4_resp = part_a["tf_bnb4"][resp_start_lp:resp_end_lp]
vllm_int4_resp = part_a["vllm_int4_aligned"][resp_start_lp:resp_end_lp]
tf_bf16_resp = part_a["tf_bf16"][resp_start_lp:resp_end_lp]
vllm_bf16_resp = part_a["vllm_bf16_aligned"][resp_start_lp:resp_end_lp]

gaps = [
    gap_stats(tf_bnb4_resp, tf_bf16_resp, "TF-bnb4 vs TF-bf16"),
    gap_stats(tf_bnb4_resp, vllm_int4_resp, "TF-bnb4 vs vLLM-INT4"),
    gap_stats(vllm_int4_resp, vllm_bf16_resp, "vLLM-INT4 vs vLLM-bf16"),
    gap_stats(tf_bf16_resp, vllm_bf16_resp, "TF-bf16 vs vLLM-bf16"),
]
print("\nPart A gap on RESPONSE TOKENS ONLY:")
for g in gaps:
    print(f"  {g['label']:30s}  mean={g['mean']:.4f}  median={g['median']:.4f}  max={g['max']:.3f}  (n={g['n']})")

# ── vLLM scoring helper ─────────────────────────────────────────────────
import urllib.request

def vllm_logprobs(token_ids, model_name, lora_name=None, port=PORT):
    body = {
        "model": lora_name if lora_name else model_name,
        "prompt": token_ids,
        "max_tokens": 1,
        "prompt_logprobs": 1,
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read())
    prompt_lps = result["choices"][0]["prompt_logprobs"]
    lps = []
    for entry in prompt_lps:
        if entry is None or len(entry) == 0:
            lps.append(None)
        else:
            tok_str = list(entry.keys())[0]
            lps.append(entry[tok_str]["logprob"])
    return lps

# ── vLLM BEFORE adapter ─────────────────────────────────────────────────
print("\n" + "="*60)
print("vLLM (INT4 base, no adapter)")
print("="*60)

vllm_lps_before = vllm_logprobs(train_ids, INT4_MODEL)
# vllm_lps_before[i] = log P(token[i] | token[0..i-1])
# Response tokens: indices 70..169
vllm_resp_before = [lp for lp in vllm_lps_before[RESPONSE_START:TRAIN_END] if lp is not None]
vllm_sum_before = sum(vllm_resp_before)
vllm_mean_before = vllm_sum_before / len(vllm_resp_before)
print(f"Response log-prob sum (100 tokens): {vllm_sum_before:.4f}")
print(f"Response log-prob mean: {vllm_mean_before:.4f}")

# ── Hot-load adapter ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("Hot-loading adapter_c into vLLM")
print("="*60)

lora_req = {"lora_name": "adapter_c", "lora_path": ADAPTER_DIR}
req = urllib.request.Request(
    f"http://localhost:{PORT}/v1/load_lora_adapter",
    data=json.dumps(lora_req).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    print(f"Load response: {resp.read().decode()}")

# ── vLLM AFTER adapter ──────────────────────────────────────────────────
print("\n" + "="*60)
print("vLLM (INT4 + adapter_c)")
print("="*60)

vllm_lps_after = vllm_logprobs(train_ids, INT4_MODEL, lora_name="adapter_c")
vllm_resp_after = [lp for lp in vllm_lps_after[RESPONSE_START:TRAIN_END] if lp is not None]
vllm_sum_after = sum(vllm_resp_after)
vllm_mean_after = vllm_sum_after / len(vllm_resp_after)
print(f"Response log-prob sum (100 tokens): {vllm_sum_after:.4f}")
print(f"Response log-prob mean: {vllm_mean_after:.4f}")

vllm_improvement = vllm_sum_after - vllm_sum_before

# ── Trainer side: re-score base and adapter ──────────────────────────────
print("\n" + "="*60)
print("Loading trainer model (bnb 4-bit) on GPU 1")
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

input_ids = torch.tensor([train_ids], device=model.device)

# Score BASE (no adapter)
print("\nScoring trainer BASE (no adapter)...")
with torch.no_grad():
    logits = model(input_ids).logits
log_probs = torch.log_softmax(logits[0], dim=-1)
target_ids = torch.tensor(train_ids[1:], device=log_probs.device)
token_lps = log_probs[:-1].gather(1, target_ids.unsqueeze(1)).squeeze(1)
# lp[i] = log P(token[i+1] | token[0..i])
# Response: predicting tokens 70..169 -> indices 69..168
resp_lps_before = token_lps[RESPONSE_START-1:TRAIN_END-1].detach().cpu().tolist()
trainer_sum_before = sum(resp_lps_before)
trainer_mean_before = trainer_sum_before / len(resp_lps_before)
print(f"Response log-prob sum (100 tokens): {trainer_sum_before:.4f}")
print(f"Response log-prob mean: {trainer_mean_before:.4f}")

del logits, log_probs, token_lps
torch.cuda.empty_cache()

# Load adapter on top
print("\nLoading adapter_c on trainer model...")
# Need to use the original adapter (before key patching) for PEFT
# Actually PEFT saved it with base_model.model.model keys, and we patched to
# base_model.model.language_model.model for vLLM. The safetensors on disk
# has the patched keys. Let's re-load from scratch with PEFT.

# The adapter_config.json still has base_model_name_or_path = Qwen/Qwen3.8-27B
# and the safetensors has language_model.model keys. We need to unpatch for PEFT.
import safetensors.torch as sft

adapter_file = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")
state = sft.load_file(adapter_file)

# Check what keys look like
sample_key = list(state.keys())[0]
print(f"  Sample key: {sample_key}")

if "language_model.model." in sample_key:
    # Need to create a temp copy with unpatched keys for PEFT
    import tempfile, shutil
    tmp_adapter = os.path.join(OUT_DIR, "adapter_c_unpatch")
    if os.path.exists(tmp_adapter):
        shutil.rmtree(tmp_adapter)
    shutil.copytree(ADAPTER_DIR, tmp_adapter)

    unpatched = {}
    for k, v in state.items():
        new_k = k.replace("base_model.model.language_model.model.", "base_model.model.model.", 1)
        unpatched[new_k] = v
    sft.save_file(unpatched, os.path.join(tmp_adapter, "adapter_model.safetensors"))
    print(f"  Created unpatched copy at {tmp_adapter}")
    adapter_load_path = tmp_adapter
else:
    adapter_load_path = ADAPTER_DIR

model = PeftModel.from_pretrained(model, adapter_load_path)
model.eval()
print("  Adapter loaded")

# Score WITH adapter
print("\nScoring trainer WITH adapter...")
with torch.no_grad():
    logits = model(input_ids).logits
log_probs = torch.log_softmax(logits[0], dim=-1)
token_lps = log_probs[:-1].gather(1, target_ids.unsqueeze(1)).squeeze(1)
resp_lps_after = token_lps[RESPONSE_START-1:TRAIN_END-1].detach().cpu().tolist()
trainer_sum_after = sum(resp_lps_after)
trainer_mean_after = trainer_sum_after / len(resp_lps_after)
print(f"Response log-prob sum (100 tokens): {trainer_sum_after:.4f}")
print(f"Response log-prob mean: {trainer_mean_after:.4f}")

trainer_improvement = trainer_sum_after - trainer_sum_before

# ── Per-token comparison ─────────────────────────────────────────────────
# Align: trainer lp[i] = log P(token[i+1] | ...), vLLM lp[i] = log P(token[i] | ...)
# For response tokens 70..169:
# trainer: indices 69..168 in token_lps (predict tokens 70..169)
# vLLM: indices 70..169 in vllm_lps (logprob of tokens 70..169)
# So trainer_resp[j] and vllm_resp[j] both describe the same token

trainer_delta = [a - b for a, b in zip(resp_lps_after, resp_lps_before)]
vllm_delta_raw = vllm_lps_after[RESPONSE_START:TRAIN_END]
vllm_before_raw = vllm_lps_before[RESPONSE_START:TRAIN_END]
vllm_delta = []
for i in range(100):
    a = vllm_delta_raw[i]
    b = vllm_before_raw[i]
    if a is not None and b is not None:
        vllm_delta.append(a - b)
    else:
        vllm_delta.append(None)

# Per-token improvement correlation
valid_pairs = [(t, v) for t, v in zip(trainer_delta, vllm_delta) if v is not None]
t_arr = np.array([p[0] for p in valid_pairs])
v_arr = np.array([p[1] for p in valid_pairs])
corr = np.corrcoef(t_arr, v_arr)[0, 1]
per_token_gap = np.abs(t_arr - v_arr)

# ── Final report ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL REPORT")
print("="*60)

print(f"\n{'':30s} {'Sum logprob':>12s} {'Mean logprob':>12s}")
print("-"*60)
print(f"{'Trainer (bnb) BEFORE':30s} {trainer_sum_before:12.4f} {trainer_mean_before:12.4f}")
print(f"{'Trainer (bnb) AFTER':30s} {trainer_sum_after:12.4f} {trainer_mean_after:12.4f}")
print(f"{'Trainer improvement':30s} {trainer_improvement:+12.4f} {trainer_improvement/100:+12.4f}")
print()
print(f"{'vLLM (INT4) BEFORE':30s} {vllm_sum_before:12.4f} {vllm_mean_before:12.4f}")
print(f"{'vLLM (INT4) AFTER':30s} {vllm_sum_after:12.4f} {vllm_mean_after:12.4f}")
print(f"{'vLLM improvement':30s} {vllm_improvement:+12.4f} {vllm_improvement/100:+12.4f}")

transfer_ratio = vllm_improvement / trainer_improvement if trainer_improvement != 0 else float('nan')
print(f"\nTransfer ratio (vLLM / trainer): {transfer_ratio:.4f}")
print(f"Improvement gap (sum): {abs(vllm_improvement - trainer_improvement):.4f}")
print(f"Improvement gap (per token): {abs(vllm_improvement - trainer_improvement)/100:.4f}")

print(f"\nPer-token improvement correlation: {corr:.4f}")
print(f"Per-token |delta_trainer - delta_vllm|: mean={per_token_gap.mean():.4f}, median={np.median(per_token_gap):.4f}, max={per_token_gap.max():.4f}")

print(f"\nPart A base-model gap on RESPONSE TOKENS ONLY:")
for g in gaps:
    print(f"  {g['label']:30s}  mean={g['mean']:.4f}  median={g['median']:.4f}  max={g['max']:.3f}")

# Save
results = {
    "trainer_before": {"sum": trainer_sum_before, "mean": trainer_mean_before, "per_token": resp_lps_before},
    "trainer_after": {"sum": trainer_sum_after, "mean": trainer_mean_after, "per_token": resp_lps_after},
    "trainer_improvement": trainer_improvement,
    "vllm_before": {"sum": vllm_sum_before, "mean": vllm_mean_before,
                    "per_token": [lp for lp in vllm_lps_before[RESPONSE_START:TRAIN_END]]},
    "vllm_after": {"sum": vllm_sum_after, "mean": vllm_mean_after,
                   "per_token": [lp for lp in vllm_lps_after[RESPONSE_START:TRAIN_END]]},
    "vllm_improvement": vllm_improvement,
    "transfer_ratio": transfer_ratio,
    "per_token_correlation": float(corr),
    "per_token_gap": {"mean": float(per_token_gap.mean()), "median": float(np.median(per_token_gap)),
                      "max": float(per_token_gap.max())},
    "response_gaps_part_a": gaps,
}
with open(os.path.join(OUT_DIR, "part_c_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {os.path.join(OUT_DIR, 'part_c_results.json')}")
print("Done.")
