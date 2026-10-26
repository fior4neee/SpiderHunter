"""Step 7b: Compare per-token logprobs across Run A, Run B, and bitsandbytes 4-bit.

Uses a fixed prompt, generates ~150 tokens with the vLLM-served base model (Run A),
then computes logprobs for those same tokens under:
  1. Run A's vLLM server (already captured)
  2. Run B's vLLM server (already captured)
  3. Local bitsandbytes 4-bit model via transformers

Reports mean/max absolute per-token logprob difference and summed logprob difference.
"""
import json
import os
import sys
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OUT_DIR = "/workspace/lora_smoke"
BASE_MODEL = "Qwen/Qwen3.8-27B"

PROMPT_MESSAGES = [{"role": "user", "content": "Explain the difference between INNER JOIN and LEFT JOIN in SQL, with a short example of each."}]

def load_vllm_logprobs(run_label):
    """Load the step7b logprobs file saved by the vLLM collection step."""
    path = f"{OUT_DIR}/{run_label}_step7b_logprobs.json"
    if not os.path.exists(path):
        print(f"  {path} not found")
        return None
    with open(path) as f:
        return json.load(f)

def compute_bnb_logprobs(token_ids, tokenizer):
    """Load bnb 4-bit model and compute per-token logprobs for the given token sequence."""
    print("Loading bitsandbytes 4-bit model...")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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

    input_ids = torch.tensor([token_ids], device=model.device)

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits  # (1, seq_len, vocab)

    log_probs = torch.log_softmax(logits.float(), dim=-1)

    # For each position i, the logprob of the NEXT token (token_ids[i+1])
    # logits at position i predict token at position i+1
    per_token_logprobs = []
    for i in range(len(token_ids) - 1):
        next_token = token_ids[i + 1]
        lp = log_probs[0, i, next_token].item()
        per_token_logprobs.append(lp)

    del model
    torch.cuda.empty_cache()
    import gc; gc.collect()

    return per_token_logprobs

def compare_logprobs(name_a, logprobs_a, name_b, logprobs_b, tokens_for_display=None):
    """Compare two logprob sequences and report stats."""
    min_len = min(len(logprobs_a), len(logprobs_b))
    if min_len == 0:
        print(f"  Cannot compare: empty sequences")
        return None

    a = np.array(logprobs_a[:min_len])
    b = np.array(logprobs_b[:min_len])
    diff = np.abs(a - b)

    result = {
        "compared_tokens": min_len,
        "mean_abs_diff": float(np.mean(diff)),
        "max_abs_diff": float(np.max(diff)),
        "max_abs_diff_position": int(np.argmax(diff)),
        "sum_logprob_a": float(np.sum(a)),
        "sum_logprob_b": float(np.sum(b)),
        "sum_logprob_diff": float(np.sum(a) - np.sum(b)),
    }

    print(f"\n  {name_a} vs {name_b} ({min_len} tokens):")
    print(f"    Mean |diff|:        {result['mean_abs_diff']:.6f}")
    print(f"    Max  |diff|:        {result['max_abs_diff']:.6f} (at position {result['max_abs_diff_position']})")
    print(f"    Sum logprob {name_a}: {result['sum_logprob_a']:.4f}")
    print(f"    Sum logprob {name_b}: {result['sum_logprob_b']:.4f}")
    print(f"    Sum diff:           {result['sum_logprob_diff']:.4f}")

    # Show first 10 tokens side by side
    if tokens_for_display:
        print(f"\n    First 10 tokens side by side:")
        print(f"    {'pos':>4} {'token':>15} {'logprob_'+name_a:>15} {'logprob_'+name_b:>15} {'|diff|':>10}")
        for i in range(min(10, min_len)):
            tok = tokens_for_display[i+1] if tokens_for_display and i+1 < len(tokens_for_display) else "?"
            print(f"    {i:4d} {tok:>15} {logprobs_a[i]:15.6f} {logprobs_b[i]:15.6f} {diff[i]:10.6f}")

    return result

def main():
    # Load the reference data (token IDs and logprobs from Run A and Run B)
    run_a_data = load_vllm_logprobs("run_a")
    run_b_data = load_vllm_logprobs("run_b")

    if not run_a_data:
        print("ERROR: Run A logprobs not found. Run the vLLM collection step first.")
        sys.exit(1)

    token_ids = run_a_data["token_ids"]
    token_strs = run_a_data.get("tokens", [])

    print(f"Token sequence length: {len(token_ids)}")
    print(f"Prompt: {run_a_data.get('prompt', '?')}")

    # Compute bnb logprobs
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    bnb_logprobs = compute_bnb_logprobs(token_ids, tokenizer)
    print(f"Computed {len(bnb_logprobs)} logprobs from bnb 4-bit model")

    results = {}

    # Compare Run A vs bnb
    print("\n" + "="*60)
    print("Run A (unquantised bf16) vs bitsandbytes 4-bit")
    print("="*60)
    if run_a_data:
        results["run_a_vs_bnb"] = compare_logprobs(
            "RunA", run_a_data["logprobs"],
            "BNB", bnb_logprobs,
            token_strs
        )

    # Compare Run B vs bnb
    print("\n" + "="*60)
    print("Run B (AWQ 4-bit) vs bitsandbytes 4-bit")
    print("="*60)
    if run_b_data:
        results["run_b_vs_bnb"] = compare_logprobs(
            "RunB", run_b_data["logprobs"],
            "BNB", bnb_logprobs,
            token_strs
        )

    # Also compare Run A vs Run B
    if run_a_data and run_b_data:
        print("\n" + "="*60)
        print("Run A (unquantised bf16) vs Run B (AWQ 4-bit)")
        print("="*60)
        results["run_a_vs_run_b"] = compare_logprobs(
            "RunA", run_a_data["logprobs"],
            "RunB", run_b_data["logprobs"],
            token_strs
        )

    with open(f"{OUT_DIR}/step7b_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved comparison to {OUT_DIR}/step7b_comparison.json")

if __name__ == "__main__":
    main()
