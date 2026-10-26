"""Steps 3-7: Test baseline, adapter loading, hot-swapping, and name reuse.
Usage: python3 step3_to_7_test_v2.py <run_label>
  run_label: 'run_a' or 'run_b'
"""
import json
import time
import sys
import os
import requests

RUN_LABEL = sys.argv[1] if len(sys.argv) > 1 else "run_unknown"
BASE_URL = "http://localhost:8001"
OUT_DIR = "/workspace/lora_smoke"
PROMPT = "List three SQL aggregate functions."

def get_base_model_name():
    r = requests.get(f"{BASE_URL}/v1/models", timeout=30)
    models = r.json()["data"]
    for m in models:
        if "adapter" not in m["id"].lower():
            return m["id"]
    return models[0]["id"]

def chat_completion(model_name, label):
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 40,
        "logprobs": True,
        "top_logprobs": 5,
    }
    print(f"\n--- {label}: requesting model={model_name} ---")
    try:
        r = requests.post(f"{BASE_URL}/v1/chat/completions", json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        logprobs_data = data["choices"][0].get("logprobs", {})
        tokens = []
        if logprobs_data and logprobs_data.get("content"):
            for entry in logprobs_data["content"][:10]:
                tokens.append({
                    "token": entry["token"],
                    "logprob": round(entry["logprob"], 6),
                })
        print(f"  Text: {text[:120]}...")
        print(f"  First 5 logprobs: {json.dumps(tokens[:5], ensure_ascii=False)}")
        return {"text": text, "logprobs": tokens, "raw": data}
    except Exception as e:
        print(f"  ERROR: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Response: {e.response.text[:500]}")
        return None

def load_adapter(lora_name, lora_path):
    print(f"\n--- Loading adapter: {lora_name} from {lora_path} ---")
    start = time.time()
    try:
        r = requests.post(f"{BASE_URL}/v1/load_lora_adapter", json={
            "lora_name": lora_name,
            "lora_path": lora_path,
        }, timeout=120)
        elapsed = time.time() - start
        print(f"  Status: {r.status_code} (took {elapsed:.1f}s)")
        if r.status_code != 200:
            print(f"  Response: {r.text[:500]}")
        return r.status_code, elapsed
    except Exception as e:
        print(f"  ERROR: {e}")
        return None, time.time() - start

def unload_adapter(lora_name):
    print(f"\n--- Unloading adapter: {lora_name} ---")
    try:
        r = requests.post(f"{BASE_URL}/v1/unload_lora_adapter", json={
            "lora_name": lora_name,
        }, timeout=60)
        print(f"  Status: {r.status_code}")
        if r.status_code != 200:
            print(f"  Response: {r.text[:500]}")
        return r.status_code
    except Exception as e:
        print(f"  ERROR: {e}")
        return None

def list_models():
    r = requests.get(f"{BASE_URL}/v1/models", timeout=30)
    models = [m["id"] for m in r.json()["data"]]
    print(f"  Available models: {models}")
    return models

def logprobs_match(a, b):
    if not a or not b:
        return False
    min_len = min(len(a), len(b))
    if min_len == 0:
        return False
    matches = sum(1 for i in range(min_len)
                  if a[i]["token"] == b[i]["token"]
                  and abs(a[i]["logprob"] - b[i]["logprob"]) < 0.01)
    return matches / min_len > 0.9

BASE_MODEL = get_base_model_name()
print(f"Base model name: {BASE_MODEL}")
results = {}

# Step 3
print("\n" + "="*60)
print(f"STEP 3 [{RUN_LABEL}]: Baseline request")
print("="*60)
baseline = chat_completion(BASE_MODEL, "Baseline")
if baseline:
    results["step3"] = "PASS"
    with open(f"{OUT_DIR}/{RUN_LABEL}_step3_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)
else:
    results["step3"] = "FAIL"
    print("Cannot continue without baseline.")
    with open(f"{OUT_DIR}/{RUN_LABEL}_results.json", "w") as f:
        json.dump(results, f, indent=2)
    sys.exit(1)

# Step 4
print("\n" + "="*60)
print(f"STEP 4 [{RUN_LABEL}]: Load adapter_a")
print("="*60)
status, load_a_time = load_adapter("adapter_a", f"{OUT_DIR}/adapter_a")
if status == 200:
    models = list_models()
    if "adapter_a" in models:
        results["step4"] = "PASS"
        results["step4_load_time"] = f"{load_a_time:.1f}s"
    else:
        results["step4"] = "FAIL (not in model list)"
else:
    results["step4"] = f"FAIL (status={status})"

# Step 5
print("\n" + "="*60)
print(f"STEP 5 [{RUN_LABEL}]: Verify adapter_a changes output")
print("="*60)
adapter_a_result = chat_completion("adapter_a", "Adapter A")
if adapter_a_result:
    if logprobs_match(baseline["logprobs"], adapter_a_result["logprobs"]):
        results["step5"] = "FAIL (matches baseline)"
    else:
        results["step5"] = "PASS (differs from baseline)"
    with open(f"{OUT_DIR}/{RUN_LABEL}_step5_adapter_a.json", "w") as f:
        json.dump(adapter_a_result, f, indent=2, ensure_ascii=False)
else:
    results["step5"] = "FAIL (no response)"

# Step 6
print("\n" + "="*60)
print(f"STEP 6 [{RUN_LABEL}]: Load adapter_b, verify independence")
print("="*60)
status_b, load_b_time = load_adapter("adapter_b", f"{OUT_DIR}/adapter_b")
adapter_b_result = None
if status_b == 200:
    models = list_models()
    results["step6_load_time"] = f"{load_b_time:.1f}s"
    adapter_b_result = chat_completion("adapter_b", "Adapter B")
    if adapter_b_result:
        b_vs_base = logprobs_match(baseline["logprobs"], adapter_b_result["logprobs"])
        b_vs_a = logprobs_match(adapter_a_result["logprobs"], adapter_b_result["logprobs"]) if adapter_a_result else False
        if b_vs_base:
            results["step6_adapter_b"] = "FAIL (matches baseline)"
        elif b_vs_a:
            results["step6_adapter_b"] = "FAIL (matches adapter_a)"
        else:
            results["step6_adapter_b"] = "PASS (differs from both)"
        with open(f"{OUT_DIR}/{RUN_LABEL}_step6_adapter_b.json", "w") as f:
            json.dump(adapter_b_result, f, indent=2, ensure_ascii=False)
    else:
        results["step6_adapter_b"] = "FAIL (no response)"

    base_recheck = chat_completion(BASE_MODEL, "Base recheck")
    if base_recheck:
        if logprobs_match(baseline["logprobs"], base_recheck["logprobs"]):
            results["step6_base_intact"] = "PASS"
        else:
            results["step6_base_intact"] = "FAIL (base changed!)"
        with open(f"{OUT_DIR}/{RUN_LABEL}_step6_base_recheck.json", "w") as f:
            json.dump(base_recheck, f, indent=2, ensure_ascii=False)
    else:
        results["step6_base_intact"] = "FAIL (no response)"
else:
    results["step6_adapter_b"] = f"FAIL (status={status_b})"
    results["step6_base_intact"] = "SKIPPED"

# Step 7
print("\n" + "="*60)
print(f"STEP 7 [{RUN_LABEL}]: Name reuse test")
print("="*60)
unload_status = unload_adapter("adapter_a")
if unload_status == 200:
    status_reuse, reuse_time = load_adapter("adapter_a", f"{OUT_DIR}/adapter_b")
    if status_reuse == 200:
        reused_result = chat_completion("adapter_a", "Reused name (adapter_b weights)")
        if reused_result:
            matches_old_a = logprobs_match(adapter_a_result["logprobs"], reused_result["logprobs"]) if adapter_a_result else False
            matches_b = logprobs_match(adapter_b_result["logprobs"], reused_result["logprobs"]) if adapter_b_result else False
            if matches_b and not matches_old_a:
                results["step7"] = "PASS — name refreshed (safe to reuse names)"
            elif matches_old_a and not matches_b:
                results["step7"] = "FAIL — stale weights (must use new name each time)"
            else:
                results["step7"] = f"UNCLEAR — matches_old_a={matches_old_a}, matches_b={matches_b}"
            with open(f"{OUT_DIR}/{RUN_LABEL}_step7_reused.json", "w") as f:
                json.dump(reused_result, f, indent=2, ensure_ascii=False)
        else:
            results["step7"] = "FAIL (no response)"
    else:
        results["step7"] = f"FAIL (reload status={status_reuse})"
else:
    results["step7"] = f"FAIL (unload status={unload_status})"

# Summary
print("\n" + "="*60)
print(f"RESULTS [{RUN_LABEL}]")
print("="*60)
for k, v in sorted(results.items()):
    print(f"  {k}: {v}")
with open(f"{OUT_DIR}/{RUN_LABEL}_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUT_DIR}/{RUN_LABEL}_results.json")
