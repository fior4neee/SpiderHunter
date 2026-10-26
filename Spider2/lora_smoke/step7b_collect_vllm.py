"""Collect per-token logprobs from a running vLLM server for Step 7b comparison.

Usage: python3 step7b_collect_vllm.py <run_label>

For the first run (run_a), generates a response and saves the token IDs.
For subsequent runs, uses the same token IDs (from run_a) to get comparable logprobs.
"""
import json
import sys
import requests

RUN_LABEL = sys.argv[1] if len(sys.argv) > 1 else "run_unknown"
BASE_URL = "http://localhost:8001"
OUT_DIR = "/workspace/lora_smoke"

PROMPT = "Explain the difference between INNER JOIN and LEFT JOIN in SQL, with a short example of each."
MAX_TOKENS = 150

def get_base_model_name():
    r = requests.get(f"{BASE_URL}/v1/models", timeout=30)
    models = r.json()["data"]
    for m in models:
        if "adapter" not in m["id"].lower():
            return m["id"]
    return models[0]["id"]

BASE_MODEL = get_base_model_name()
print(f"Base model: {BASE_MODEL}")

# Check if we have a reference token sequence from run_a
ref_path = f"{OUT_DIR}/run_a_step7b_logprobs.json"
ref_tokens = None

if RUN_LABEL != "run_a":
    try:
        with open(ref_path) as f:
            ref_data = json.load(f)
            ref_tokens = ref_data["token_ids"]
            print(f"Using reference token sequence from run_a ({len(ref_tokens)} tokens)")
    except FileNotFoundError:
        print(f"WARNING: {ref_path} not found — will generate fresh tokens")

if ref_tokens is None:
    # Generate a response and capture tokens
    print(f"Generating response with max_tokens={MAX_TOKENS}...")
    payload = {
        "model": BASE_MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": 1,
    }
    r = requests.post(f"{BASE_URL}/v1/chat/completions", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    content = data["choices"][0]["message"]["content"]
    lp_content = data["choices"][0].get("logprobs", {}).get("content", [])

    print(f"Generated {len(lp_content)} tokens")
    print(f"Text: {content[:200]}...")

    # We need to tokenize the full prompt+response to get token IDs
    # Use the tokenizer endpoint or reconstruct from logprobs
    # vLLM chat/completions logprobs give us the completion tokens
    # We need the full sequence including prompt for the bnb comparison

    # Use the completions endpoint with the full text to get prompt+completion token IDs
    # First, apply chat template manually
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    messages = [{"role": "user", "content": PROMPT}]
    full_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = full_prompt + content

    full_token_ids = tokenizer.encode(full_text)
    token_strs = [tokenizer.decode([tid]) for tid in full_token_ids]

    print(f"Full sequence: {len(full_token_ids)} tokens (prompt+completion)")

    # Now get logprobs for the full sequence using completions endpoint
    # We send the full text as a prompt with max_tokens=0, echo=true, logprobs
    # But vLLM may not support echo — let's try the completions endpoint
    payload2 = {
        "model": BASE_MODEL,
        "prompt": full_token_ids,
        "max_tokens": 0,
        "temperature": 0,
        "logprobs": 1,
        "echo": True,
    }
    try:
        r2 = requests.post(f"{BASE_URL}/v1/completions", json=payload2, timeout=120)
        r2.raise_for_status()
        data2 = r2.json()
        lp_data = data2["choices"][0].get("logprobs", {})
        all_logprobs = lp_data.get("token_logprobs", [])
        all_tokens = lp_data.get("tokens", [])
        print(f"Got {len(all_logprobs)} logprobs from completions endpoint (echo=True)")
    except Exception as e:
        print(f"Completions with echo failed: {e}")
        # Fallback: just use chat completion logprobs for the completion part
        # and None for the prompt part
        prompt_token_ids = tokenizer.encode(full_prompt)
        n_prompt = len(prompt_token_ids)
        # The completion logprobs start after the prompt
        all_logprobs = [None] * n_prompt
        for entry in lp_content:
            all_logprobs.append(entry["logprob"])
        all_tokens = token_strs
        print(f"Fallback: {len(all_logprobs)} logprobs ({n_prompt} prompt + {len(lp_content)} completion)")

    # Save: only the per-token logprobs where we have a "next token" to predict
    # logprobs[i] = log P(token[i] | token[0..i-1])
    # Position 0 has no conditioning, so logprob is typically None
    # For comparison, we'll use positions where all methods have logprobs
    save_data = {
        "prompt": PROMPT,
        "full_text": full_text,
        "token_ids": full_token_ids,
        "tokens": token_strs,
        "logprobs": [lp if lp is not None else 0.0 for lp in all_logprobs],
        "n_tokens": len(full_token_ids),
        "model": BASE_MODEL,
        "run_label": RUN_LABEL,
    }
else:
    # Use the reference tokens — score them with this server
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print(f"Scoring {len(ref_tokens)} reference tokens...")
    payload = {
        "model": BASE_MODEL,
        "prompt": ref_tokens,
        "max_tokens": 0,
        "temperature": 0,
        "logprobs": 1,
        "echo": True,
    }
    try:
        r = requests.post(f"{BASE_URL}/v1/completions", json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        lp_data = data["choices"][0].get("logprobs", {})
        all_logprobs = lp_data.get("token_logprobs", [])
        all_tokens = lp_data.get("tokens", [])
        print(f"Got {len(all_logprobs)} logprobs")
    except Exception as e:
        print(f"ERROR scoring reference tokens: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Response: {e.response.text[:500]}")
        sys.exit(1)

    token_strs = [tokenizer.decode([tid]) for tid in ref_tokens]
    save_data = {
        "prompt": PROMPT,
        "token_ids": ref_tokens,
        "tokens": token_strs,
        "logprobs": [lp if lp is not None else 0.0 for lp in all_logprobs],
        "n_tokens": len(ref_tokens),
        "model": BASE_MODEL,
        "run_label": RUN_LABEL,
    }

out_path = f"{OUT_DIR}/{RUN_LABEL}_step7b_logprobs.json"
with open(out_path, "w") as f:
    json.dump(save_data, f, indent=2, ensure_ascii=False)
print(f"\nSaved to {out_path}")
