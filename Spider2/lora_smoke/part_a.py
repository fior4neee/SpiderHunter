"""Part A: Diagnose the logprob gap between quantisation methods.

A1: Score the token sequence with transformers in bf16 (no quantisation)
A2: Compare with vLLM-bf16 logprobs — should match within ~0.05 nats/token
    If not, investigate and fix alignment/scoring issues
A3: Score with bitsandbytes 4-bit, compare all four methods
"""
import json, os, sys, gc, warnings
import torch
import numpy as np

OUT_DIR = "/workspace/lora_smoke"
BASE_MODEL = "Qwen/Qwen3.8-27B"

# ── Load reference data ──────────────────────────────────────
print("=" * 60)
print("Loading reference data")
print("=" * 60)

with open(f"{OUT_DIR}/run_a_step7b_logprobs.json") as f:
    run_a_data = json.load(f)
token_ids = run_a_data["token_ids"]

with open(f"{OUT_DIR}/run_b_step7b_logprobs.json") as f:
    run_b_data = json.load(f)

vllm_bf16_raw = run_a_data["logprobs"]   # 222 values
vllm_int4_raw = run_b_data["logprobs"]   # 222 values

# vLLM logprobs[i] = log P(token[i] | token[0..i-1])
# vLLM logprobs[0] = None → 0.0  (first token, no conditioning)
# transformers logits[i] predict token[i+1], so:
#   tf[i] = log P(token[i+1] | token[0..i])
# Alignment: vLLM[k] ↔ tf[k-1]  for k = 1..N-1
# So compare vLLM[1:] with tf[0:]

vllm_bf16 = vllm_bf16_raw[1:]  # 221 values, positions 1..221
vllm_int4 = vllm_int4_raw[1:]  # 221 values

print(f"Sequence: {len(token_ids)} tokens → {len(vllm_bf16)} comparable logprobs")

zeros_bf16 = [i for i, x in enumerate(vllm_bf16) if x == 0.0]
zeros_int4 = [i for i, x in enumerate(vllm_int4) if x == 0.0]
print(f"vLLM-bf16 zero positions (after shift): {zeros_bf16}")
print(f"vLLM-INT4 zero positions (after shift): {zeros_int4}")

# ── Helper ───────────────────────────────────────────────────
def score_sequence(model, token_ids_list):
    """Return 221 logprobs: lp[i] = log P(token[i+1] | token[0..i])."""
    input_ids = torch.tensor([token_ids_list], dtype=torch.long, device="cuda:0")
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    result = []
    for i in range(len(token_ids_list) - 1):
        lp = log_probs[0, i, token_ids_list[i + 1]].item()
        result.append(lp)
    del logits, log_probs, out
    return result

def compare(name_a, lp_a, name_b, lp_b, token_ids_list, tokenizer, valid_mask=None):
    """Compare two aligned logprob lists, optionally masking out invalid positions."""
    assert len(lp_a) == len(lp_b), f"Length mismatch: {len(lp_a)} vs {len(lp_b)}"
    n = len(lp_a)
    if valid_mask is None:
        valid_mask = [True] * n
    valid_idx = [i for i in range(n) if valid_mask[i]]
    a = np.array([lp_a[i] for i in valid_idx])
    b = np.array([lp_b[i] for i in valid_idx])
    diff = np.abs(a - b)
    stats = {
        "n_compared": len(valid_idx),
        "mean_abs_diff": float(np.mean(diff)),
        "max_abs_diff": float(np.max(diff)),
        "median_abs_diff": float(np.median(diff)),
    }
    print(f"\n  {name_a} vs {name_b} ({len(valid_idx)}/{n} positions):")
    print(f"    Mean |diff|:   {stats['mean_abs_diff']:.6f}")
    print(f"    Max  |diff|:   {stats['max_abs_diff']:.6f}")
    print(f"    Median |diff|: {stats['median_abs_diff']:.6f}")

    worst = sorted(valid_idx, key=lambda i: abs(lp_a[i] - lp_b[i]), reverse=True)[:10]
    print(f"    10 worst positions:")
    print(f"    {'idx':>4} {'token':>15} {name_a:>12} {name_b:>12} {'|diff|':>10}")
    for i in worst:
        tok = tokenizer.decode([token_ids_list[i + 1]])
        print(f"    {i:4d} {tok:>15} {lp_a[i]:12.6f} {lp_b[i]:12.6f} {abs(lp_a[i]-lp_b[i]):10.6f}")
    return stats

# ── A1: Score with transformers bf16 ─────────────────────────
print("\n" + "=" * 60)
print("A1: Scoring with transformers bf16 (no quantisation)")
print("=" * 60)

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import transformers

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
print(f"transformers {transformers.__version__}, torch {torch.__version__}")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    load_warnings = [str(w.message) for w in caught]

model.eval()
print(f"Model class: {type(model).__name__}")
if load_warnings:
    print(f"Load warnings ({len(load_warnings)}):")
    for w in load_warnings[:5]:
        print(f"  {w[:200]}")

# Check internal structure
if hasattr(model, "language_model"):
    print(f"Has language_model: {type(model.language_model).__name__}")
if hasattr(model, "model"):
    print(f"Has model: {type(model.model).__name__}")

tf_bf16 = score_sequence(model, token_ids)
print(f"Computed {len(tf_bf16)} logprobs")

del model
torch.cuda.empty_cache(); gc.collect()

# ── A2: Compare TF-bf16 vs vLLM-bf16 ────────────────────────
print("\n" + "=" * 60)
print("A2: transformers-bf16 vs vLLM-bf16")
print("=" * 60)

# Mask out positions where vLLM returned 0.0 (None)
valid_bf16 = [vllm_bf16[i] != 0.0 for i in range(221)]
stats_a2 = compare("TF-bf16", tf_bf16, "vLLM-bf16", list(vllm_bf16), token_ids, tokenizer, valid_bf16)

gap_ok = stats_a2["mean_abs_diff"] < 0.05
print(f"\n  Match within 0.05 nats/token? {'YES' if gap_ok else 'NO'}")

if not gap_ok:
    print("\n  INVESTIGATING: checking chat template, enable_thinking, model class...")
    msgs = [{"role": "user", "content": "Explain the difference between INNER JOIN and LEFT JOIN in SQL, with a short example of each."}]

    # Try with and without thinking
    for think in [True, False]:
        try:
            templated = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=think)
            templated_ids = tokenizer.encode(templated)
            match = token_ids[:len(templated_ids)] == templated_ids
            print(f"  enable_thinking={think}: template={len(templated_ids)} tokens, match={match}")
            print(f"    Template start: {repr(templated[:120])}")
        except Exception as e:
            print(f"  enable_thinking={think}: {e}")

    print(f"  Reference token_ids[:5]: {token_ids[:5]}")

# ── A3: Score with bitsandbytes 4-bit ────────────────────────
print("\n" + "=" * 60)
print("A3: Scoring with bitsandbytes 4-bit")
print("=" * 60)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    bnb_load_warnings = [str(w.message) for w in caught]

model.eval()
print(f"Model class: {type(model).__name__}")
if bnb_load_warnings:
    print(f"Load warnings ({len(bnb_load_warnings)}):")
    for w in bnb_load_warnings[:5]:
        print(f"  {w[:200]}")

# Report quantised vs not quantised
bnb_layers = []
non_bnb_layers = []
for name, module in model.named_modules():
    cls = type(module).__name__
    if "4bit" in cls.lower() or "bnb" in cls.lower():
        bnb_layers.append((name, cls))
    elif "linear" in cls.lower():
        non_bnb_layers.append((name, cls))
print(f"Quantised layers: {len(bnb_layers)} (sample: {[x[1] for x in bnb_layers[:3]]})")
print(f"Non-quantised linear: {len(non_bnb_layers)} (sample: {[f'{x[0]}({x[1]})' for x in non_bnb_layers[:3]]})")

tf_bnb = score_sequence(model, token_ids)
print(f"Computed {len(tf_bnb)} logprobs")

del model
torch.cuda.empty_cache(); gc.collect()

# ── Final comparison table ───────────────────────────────────
print("\n" + "=" * 60)
print("FINAL COMPARISON TABLE (properly aligned)")
print("=" * 60)

methods = {
    "vLLM-bf16": list(vllm_bf16),
    "TF-bf16":   tf_bf16,
    "vLLM-INT4": list(vllm_int4),
    "TF-bnb4":   tf_bnb,
}

# Valid = positions where both vLLM methods have non-zero logprobs
all_valid = [vllm_bf16[i] != 0.0 and vllm_int4[i] != 0.0 for i in range(221)]
n_valid = sum(all_valid)
print(f"Positions with all vLLM non-zero: {n_valid}/221\n")

pairs = [
    ("TF-bf16",   "vLLM-bf16"),
    ("TF-bnb4",   "TF-bf16"),
    ("TF-bnb4",   "vLLM-bf16"),
    ("vLLM-INT4", "vLLM-bf16"),
    ("vLLM-INT4", "TF-bf16"),
    ("TF-bnb4",   "vLLM-INT4"),
]

print(f"  {'Pair':>30} {'Mean |diff|':>12} {'Max |diff|':>12}")
print(f"  {'-'*30} {'-'*12} {'-'*12}")
results = {}
for name_a, name_b in pairs:
    a = np.array([methods[name_a][i] for i in range(221) if all_valid[i]])
    b = np.array([methods[name_b][i] for i in range(221) if all_valid[i]])
    d = np.abs(a - b)
    label = f"{name_a} vs {name_b}"
    results[label] = {"mean": float(np.mean(d)), "max": float(np.max(d))}
    print(f"  {label:>30} {np.mean(d):12.6f} {np.max(d):12.6f}")

# Detailed bnb vs bf16 if gap is real
print(f"\nDetailed: TF-bnb4 vs TF-bf16 (10 worst, all 221 positions):")
compare("TF-bnb4", tf_bnb, "TF-bf16", tf_bf16, token_ids, tokenizer)

# Also show the ORIGINAL (misaligned) comparison for reference
print("\n" + "=" * 60)
print("REFERENCE: original misaligned comparison (vLLM[0:221] vs bnb[0:221])")
print("=" * 60)
orig_diff = np.abs(np.array(vllm_bf16_raw[:221]) - np.array(tf_bnb[:221]))
print(f"  Mean |diff|: {np.mean(orig_diff):.6f}  (was reported as ~1.79)")
print(f"  Max  |diff|: {np.max(orig_diff):.6f}")

# Save everything
save = {
    "tf_bf16": tf_bf16,
    "tf_bnb4": tf_bnb,
    "vllm_bf16_aligned": list(vllm_bf16),
    "vllm_int4_aligned": list(vllm_int4),
    "comparison": results,
    "alignment_note": "All lists are 221 values: lp[i] = log P(token[i+1] | token[0..i])",
}
with open(f"{OUT_DIR}/part_a_results.json", "w") as f:
    json.dump(save, f, indent=2)
print(f"\nSaved to {OUT_DIR}/part_a_results.json")
