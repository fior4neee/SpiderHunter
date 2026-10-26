"""Steps 3-7: Test baseline, adapter loading, hot-swapping, and name reuse."""
import json
import time
import sys
import requests

BASE_URL = "http://localhost:8001"
OUT_DIR = "/workspace/lora_smoke"
BASE_MODEL = "Qwen/Qwen3.8-27B"
PROMPT = "List three SQL aggregate functions."

def chat_completion(model_name, label):
    """Send a chat completion and return the response with logprobs."""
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
                    "logprob": round(entry["logprob"], 4),
                })
        print(f"  Text: {text[:120]}...")
        print(f"  First logprobs: {json.dumps(tokens[:5], ensure_ascii=False)}")
        return {"text": text, "logprobs": tokens, "raw": data}
    except Exception as e:
        print(f"  ERROR: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Response: {e.response.text[:500]}")
        return None

def load_adapter(lora_name, lora_path):
    """Load a LoRA adapter via the API."""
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
    """Unload a LoRA adapter via the API."""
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
    """List available models."""
    r = requests.get(f"{BASE_URL}/v1/models", timeout=30)
    models = [m["id"] for m in r.json()["data"]]
    print(f"  Available models: {models}")
    return models

def logprobs_match(a, b):
    """Check if two logprob sequences are effectively identical."""
    if not a or not b:
        return False
    min_len = min(len(a), len(b))
    if min_len == 0:
        return False
    matches = sum(1 for i in range(min_len) if a[i]["token"] == b[i]["token"] and abs(a[i]["logprob"] - b[i]["logprob"]) < 0.01)
    return matches / min_len > 0.9

results = {}

# ---- Step 3: Baseline ----
print("\n" + "="*60)
print("STEP 3: Baseline request (base model)")
print("="*60)
baseline = chat_completion(BASE_MODEL, "Baseline")
if baseline:
    results["step3"] = "PASS"
    with open(f"{OUT_DIR}/step3_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)
else:
    results["step3"] = "FAIL"
    print("FAIL: Could not get baseline response")
    sys.exit(1)

# ---- Step 4: Load adapter_a ----
print("\n" + "="*60)
print("STEP 4: Load adapter_a at runtime")
print("="*60)
status, load_a_time = load_adapter("adapter_a", f"{OUT_DIR}/adapter_a")
if status == 200:
    models = list_models()
    if "adapter_a" in models:
        results["step4"] = "PASS"
        results["step4_load_time"] = f"{load_a_time:.1f}s"
        print(f"  PASS: adapter_a loaded and visible in /v1/models")
    else:
        results["step4"] = "FAIL"
        print(f"  FAIL: adapter_a not in model list after 200 response")
else:
    results["step4"] = f"FAIL (status={status})"

# ---- Step 5: Verify adapter_a is applied ----
print("\n" + "="*60)
print("STEP 5: Verify adapter_a changes output")
print("="*60)
adapter_a_result = chat_completion("adapter_a", "Adapter A")
if adapter_a_result:
    if logprobs_match(baseline["logprobs"], adapter_a_result["logprobs"]):
        results["step5"] = "FAIL"
        print("  FAIL: adapter_a logprobs match baseline — adapter not applied")
    else:
        results["step5"] = "PASS"
        print("  PASS: adapter_a logprobs differ from baseline — adapter IS applied")
    with open(f"{OUT_DIR}/step5_adapter_a.json", "w") as f:
        json.dump(adapter_a_result, f, indent=2, ensure_ascii=False)
else:
    results["step5"] = "FAIL (no response)"

# ---- Step 6: Load adapter_b, compare all three ----
print("\n" + "="*60)
print("STEP 6: Load adapter_b, verify independent outputs")
print("="*60)
status_b, load_b_time = load_adapter("adapter_b", f"{OUT_DIR}/adapter_b")
if status_b == 200:
    models = list_models()
    results["step6_load_time"] = f"{load_b_time:.1f}s"

    adapter_b_result = chat_completion("adapter_b", "Adapter B")
    if adapter_b_result:
        b_matches_baseline = logprobs_match(baseline["logprobs"], adapter_b_result["logprobs"])
        b_matches_a = logprobs_match(adapter_a_result["logprobs"], adapter_b_result["logprobs"]) if adapter_a_result else False

        if b_matches_baseline:
            results["step6_adapter_b"] = "FAIL (matches baseline)"
        elif b_matches_a:
            results["step6_adapter_b"] = "FAIL (matches adapter_a)"
        else:
            results["step6_adapter_b"] = "PASS (differs from both)"

        with open(f"{OUT_DIR}/step6_adapter_b.json", "w") as f:
            json.dump(adapter_b_result, f, indent=2, ensure_ascii=False)
    else:
        results["step6_adapter_b"] = "FAIL (no response)"

    # Re-check base model
    base_recheck = chat_completion(BASE_MODEL, "Base recheck")
    if base_recheck:
        if logprobs_match(baseline["logprobs"], base_recheck["logprobs"]):
            results["step6_base_intact"] = "PASS (base unchanged)"
        else:
            results["step6_base_intact"] = "FAIL (base model changed!)"
        with open(f"{OUT_DIR}/step6_base_recheck.json", "w") as f:
            json.dump(base_recheck, f, indent=2, ensure_ascii=False)
    else:
        results["step6_base_intact"] = "FAIL (no response)"
else:
    results["step6_adapter_b"] = f"FAIL (load status={status_b})"
    results["step6_base_intact"] = "SKIPPED"

# ---- Step 7: Name reuse test ----
print("\n" + "="*60)
print("STEP 7: Unload adapter_a, reload name with adapter_b's weights")
print("="*60)
unload_status = unload_adapter("adapter_a")

if unload_status == 200:
    # Load adapter_b's directory under the name "adapter_a"
    status_reuse, reuse_time = load_adapter("adapter_a", f"{OUT_DIR}/adapter_b")
    if status_reuse == 200:
        reused_result = chat_completion("adapter_a", "Reused adapter_a (should be adapter_b weights)")
        if reused_result:
            matches_old_a = logprobs_match(adapter_a_result["logprobs"], reused_result["logprobs"]) if adapter_a_result else False
            matches_b = logprobs_match(adapter_b_result["logprobs"], reused_result["logprobs"]) if adapter_b_result else False

            if matches_b and not matches_old_a:
                results["step7"] = "PASS — name was refreshed (new weights applied)"
                results["step7_detail"] = "You CAN reuse adapter names safely."
            elif matches_old_a and not matches_b:
                results["step7"] = "FAIL — stale weights kept"
                results["step7_detail"] = "You MUST use a new name for every checkpoint."
            else:
                results["step7"] = f"UNCLEAR — matches_old_a={matches_old_a}, matches_b={matches_b}"
                results["step7_detail"] = "Logprob comparison inconclusive."

            with open(f"{OUT_DIR}/step7_reused.json", "w") as f:
                json.dump(reused_result, f, indent=2, ensure_ascii=False)
        else:
            results["step7"] = "FAIL (no response after reload)"
    else:
        results["step7"] = f"FAIL (reload status={status_reuse})"
else:
    results["step7"] = f"FAIL (unload status={unload_status})"

# ---- Summary ----
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
for k, v in sorted(results.items()):
    print(f"  {k}: {v}")

with open(f"{OUT_DIR}/results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {OUT_DIR}/results.json")
