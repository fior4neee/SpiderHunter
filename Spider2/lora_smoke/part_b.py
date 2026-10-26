"""Part B: Train on the INT4 build (cyankiwi/Qwen3.8-27B-AWQ-INT4).

B1: Load in transformers on GPU 1. Report class, layer types, warnings, memory.
B2: Score the Part A sequence (no adapter). Compare with vLLM-INT4.
B3: Attach LoRA. Report trainable params.
B4: Forward+backward at 2k and 16k tokens. Report grad norms, peak memory, time.
B5: Optimizer step, save adapter, patch keys, serve in vLLM, hot-load, compare.
"""
import json, os, sys, gc, time, warnings
import torch
import numpy as np

OUT_DIR = "/workspace/lora_smoke"
# cyankiwi model has broken compressed_tensors config (group_size=0 in GatedDeltaNet).
# Trying RedHatAI official build as alternative.
INT4_MODEL = "RedHatAI/Qwen3.8-27B-INT4"
BASE_MODEL = "Qwen/Qwen3.8-27B"

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# ── Patch compressed_tensors decompression bug ───────────────
# The GatedDeltaNet in_proj_a/in_proj_b layers store unquantized weights
# but compressed_tensors tries to decompress them with group_size=0,
# which fails validation. These layers already have correct weights,
# so we skip decompression for them.
from compressed_tensors.compressors.model_compressors.model_compressor import ModelCompressor
from compressed_tensors.compressors.base import decompress_module as _orig_decompress_module
from compressed_tensors.quantization.utils.helpers import is_module_quantized
from tqdm import tqdm

def _safe_decompress_model(self, model):
    modules = [
        (name, module)
        for name, module in model.named_modules(remove_duplicate=True)
        if is_module_quantized(module)
    ]
    skipped = []
    for name, module in tqdm(modules, desc="Decompressing model"):
        try:
            _orig_decompress_module(module, self.force_compression_format)
        except Exception as e:
            if "group_size" in str(e):
                skipped.append(name)
            else:
                raise
    if skipped:
        print(f"  Skipped {len(skipped)} layers with group_size=0 (unquantized weights)")
    from compressed_tensors.quantization.quant_config import QuantizationStatus
    if self.quantization_config is not None:
        self.quantization_config.quantization_status = QuantizationStatus.DECOMPRESSED

ModelCompressor.decompress_model = _safe_decompress_model
print("Patched compressed_tensors decompression to skip group_size=0 layers")

# ── Load reference data ──────────────────────────────────────
with open(f"{OUT_DIR}/run_a_step7b_logprobs.json") as f:
    run_a_data = json.load(f)
token_ids = run_a_data["token_ids"]

with open(f"{OUT_DIR}/run_b_step7b_logprobs.json") as f:
    run_b_data = json.load(f)

# Aligned vLLM-INT4 logprobs (positions 1..221, i.e. lp[i] = log P(token[i+1]|...))
vllm_int4 = run_b_data["logprobs"][1:]  # 221 values

print(f"Reference sequence: {len(token_ids)} tokens")

# ── B1: Load INT4 model ──────────────────────────────────────
print("\n" + "=" * 60)
print("B1: Loading INT4 model on GPU 1")
print("=" * 60)

from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

tokenizer = AutoTokenizer.from_pretrained(INT4_MODEL)
print(f"transformers {transformers.__version__}, torch {torch.__version__}")

torch.cuda.reset_peak_memory_stats()
mem_before = torch.cuda.memory_allocated() / 1e9

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    model = AutoModelForCausalLM.from_pretrained(
        INT4_MODEL,
        device_map="cuda:0",  # maps to physical GPU 1 via CUDA_VISIBLE_DEVICES
        torch_dtype=torch.float16,
    )
    load_warnings = [str(w.message) for w in caught]

model.eval()
mem_after = torch.cuda.memory_allocated() / 1e9
peak_mem = torch.cuda.max_memory_allocated() / 1e9

print(f"Model class: {type(model).__name__}")
print(f"GPU memory: {mem_after:.1f} GB (peak: {peak_mem:.1f} GB)")

if load_warnings:
    print(f"Load warnings ({len(load_warnings)}):")
    for w in load_warnings[:10]:
        print(f"  {w[:200]}")

# Report layer types
layer_types = {}
for name, module in model.named_modules():
    cls = type(module).__name__
    layer_types[cls] = layer_types.get(cls, 0) + 1
print(f"Layer types:")
for cls, count in sorted(layer_types.items(), key=lambda x: -x[1])[:15]:
    print(f"  {cls}: {count}")

# Check quantised layers specifically
quant_info = []
for name, module in model.named_modules():
    cls = type(module).__name__
    if "linear" in cls.lower() or "4bit" in cls.lower():
        if len(quant_info) < 5:
            quant_info.append(f"  {name}: {cls}")
if quant_info:
    print(f"Sample linear layers:")
    for info in quant_info:
        print(info)

print("B1: PASS" if mem_after > 5 else "B1: FAIL")

# ── B2: Score sequence ───────────────────────────────────────
print("\n" + "=" * 60)
print("B2: Scoring sequence with INT4 model (no adapter)")
print("=" * 60)

input_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda:0")

with torch.no_grad():
    out = model(input_ids)
    logits = out.logits.float()

log_probs = torch.log_softmax(logits, dim=-1)
tf_int4 = []
for i in range(len(token_ids) - 1):
    lp = log_probs[0, i, token_ids[i + 1]].item()
    tf_int4.append(lp)

del logits, log_probs, out
print(f"Computed {len(tf_int4)} logprobs")

# Compare against TF-bf16 from Part A (validated to match vLLM-bf16 within 0.025)
# We use TF-bf16 as ground truth since this is a different INT4 build than Run B
try:
    part_a = json.load(open(f"{OUT_DIR}/part_a_results.json"))
    tf_bf16 = part_a["tf_bf16"]
except FileNotFoundError:
    # fallback: compare against vLLM-INT4 from Run B
    tf_bf16 = list(vllm_int4)
    print("  (Part A results not found, comparing against vLLM-INT4 from Run B)")

assert len(tf_int4) == len(tf_bf16) == 221

a = np.array(tf_bf16)
b = np.array(tf_int4)
diff = np.abs(a - b)

print(f"TF-INT4(RedHatAI) vs TF-bf16 (221 positions):")
print(f"  Mean |diff|: {np.mean(diff):.6f}")
print(f"  Max  |diff|: {np.max(diff):.6f}")
print(f"  Median |diff|: {np.median(diff):.6f}")

print(f"  First 10:")
print(f"  {'idx':>4} {'token':>15} {'TF-bf16':>12} {'TF-INT4':>12} {'|diff|':>10}")
for i in range(10):
    tok = tokenizer.decode([token_ids[i + 1]])
    print(f"  {i:4d} {tok:>15} {tf_bf16[i]:12.6f} {tf_int4[i]:12.6f} {abs(tf_bf16[i]-tf_int4[i]):10.6f}")

b2_pass = np.mean(diff) < 0.5
print(f"B2: {'PASS' if b2_pass else 'FAIL'} (mean diff = {np.mean(diff):.6f})")

# ── B3: Attach LoRA ──────────────────────────────────────────
print("\n" + "=" * 60)
print("B3: Attaching LoRA adapter")
print("=" * 60)

from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
)

try:
    model.enable_input_require_grads()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Verify LoRA attached to quantised layers
    lora_layers = []
    for name, module in model.named_modules():
        cls = type(module).__name__
        if "lora" in cls.lower() and "Linear" in cls:
            parent_name = ".".join(name.split(".")[:-1])
            lora_layers.append(f"  {name}: {cls}")
    print(f"LoRA layers found: {len(lora_layers)}")
    for info in lora_layers[:5]:
        print(info)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    b3_pass = True
    print("B3: PASS")
except Exception as e:
    print(f"B3: FAIL — {type(e).__name__}: {e}")
    b3_pass = False

# ── B4: Forward + backward pass ──────────────────────────────
print("\n" + "=" * 60)
print("B4: Forward + backward pass with gradient checkpointing")
print("=" * 60)

if b3_pass:
    model.gradient_checkpointing_enable()
    model.train()

    for seq_len in [2000, 16000]:
        print(f"\n  --- seq_len = {seq_len} ---")
        torch.cuda.reset_peak_memory_stats()

        # Create dummy input
        dummy_ids = torch.randint(0, 32000, (1, seq_len), device="cuda:0")
        labels = dummy_ids.clone()

        try:
            t0 = time.time()
            outputs = model(input_ids=dummy_ids, labels=labels)
            loss = outputs.loss
            print(f"  Forward: loss={loss.item():.4f}")

            loss.backward()
            elapsed = time.time() - t0

            # Check gradients
            grad_norms = []
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    grad_norms.append((name, p.grad.norm().item()))

            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"  Backward done in {elapsed:.1f}s")
            print(f"  Peak GPU memory: {peak:.1f} GB")
            print(f"  Parameters with gradients: {len(grad_norms)}")

            if grad_norms:
                nonzero = sum(1 for _, n in grad_norms if n > 0)
                max_grad = max(grad_norms, key=lambda x: x[1])
                print(f"  Non-zero gradients: {nonzero}/{len(grad_norms)}")
                print(f"  Max grad norm: {max_grad[0]} = {max_grad[1]:.6f}")
                print(f"  PASS (seq_len={seq_len})")
            else:
                print(f"  FAIL: no gradients found")

            model.zero_grad()

        except torch.cuda.OutOfMemoryError:
            peak = torch.cuda.max_memory_allocated() / 1e9
            print(f"  OOM at seq_len={seq_len} (peak: {peak:.1f} GB)")
            # Try to find max that fits
            if seq_len == 16000:
                torch.cuda.empty_cache()
                gc.collect()
                for try_len in [12000, 8000, 6000, 4000]:
                    try:
                        torch.cuda.reset_peak_memory_stats()
                        model.zero_grad()
                        dummy = torch.randint(0, 32000, (1, try_len), device="cuda:0")
                        lab = dummy.clone()
                        out = model(input_ids=dummy, labels=lab)
                        out.loss.backward()
                        peak = torch.cuda.max_memory_allocated() / 1e9
                        print(f"  Max fitting length: {try_len} (peak: {peak:.1f} GB)")
                        model.zero_grad()
                        del dummy, lab, out
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        gc.collect()
                        continue
            break
        except Exception as e:
            print(f"  FAIL: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()
            break
        finally:
            del dummy_ids, labels
            torch.cuda.empty_cache()

# ── B5: Optimizer step, save, serve, compare ─────────────────
print("\n" + "=" * 60)
print("B5: Optimizer step → save → patch → vLLM hot-load → compare")
print("=" * 60)

if b3_pass:
    import subprocess, shutil
    from safetensors.torch import load_file, save_file

    # One optimizer step with a short sequence
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4
    )
    dummy_ids = torch.randint(0, 32000, (1, 512), device="cuda:0")
    labels = dummy_ids.clone()
    out = model(input_ids=dummy_ids, labels=labels)
    out.loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"  Optimizer step done (loss={out.loss.item():.4f})")
    del out, dummy_ids, labels

    # Save adapter
    adapter_dir = f"{OUT_DIR}/adapter_b5"
    model.save_pretrained(adapter_dir)
    print(f"  Adapter saved to {adapter_dir}")

    # Patch keys (language_model. prefix)
    weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    tensors = load_file(weights_path)
    new_tensors = {}
    patched = 0
    for key, value in tensors.items():
        new_key = key.replace(
            "base_model.model.model.", "base_model.model.language_model.model."
        )
        if new_key != key:
            patched += 1
        new_tensors[new_key] = value
    save_file(new_tensors, weights_path)
    print(f"  Patched {patched} keys")

    # Score with the adapter through the trainer model
    model.eval()
    input_ids_t = torch.tensor([token_ids], dtype=torch.long, device="cuda:0")
    with torch.no_grad():
        out = model(input_ids_t)
        logits = out.logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    trainer_lp = []
    for i in range(len(token_ids) - 1):
        lp = log_probs[0, i, token_ids[i + 1]].item()
        trainer_lp.append(lp)
    del logits, log_probs, out

    # Save trainer logprobs
    with open(f"{OUT_DIR}/b5_trainer_logprobs.json", "w") as f:
        json.dump({"logprobs": trainer_lp, "source": "trainer-INT4+adapter_b5"}, f)
    print(f"  Trainer logprobs computed ({len(trainer_lp)} values)")

    # Clean up model to free GPU 1
    del model, optimizer
    torch.cuda.empty_cache(); gc.collect()

    # Now we need to serve the INT4 model in vLLM on GPU 0 and hot-load the adapter.
    # Since we set CUDA_VISIBLE_DEVICES=1, we can't launch vLLM here.
    # Write a helper script that Part B will call separately.
    helper = f"""#!/bin/bash
# Run this with CUDA_VISIBLE_DEVICES=0 (physical GPU 0)
set -e

# Start vLLM
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True python3 -m vllm.entrypoints.openai.api_server \\
  --model {INT4_MODEL} \\
  --port 8001 \\
  --max-model-len 16384 \\
  --enable-lora \\
  --max-lora-rank 16 \\
  --dtype float16 \\
  > {OUT_DIR}/b5_vllm.log 2>&1 &

VLLM_PID=$!
echo "vLLM PID: $VLLM_PID"

# Wait for ready
for i in $(seq 1 120); do
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "FAILED: vLLM exited"
    tail -20 {OUT_DIR}/b5_vllm.log
    exit 1
  fi
  if curl -s http://localhost:8001/v1/models > /dev/null 2>&1; then
    echo "Server ready in ${{i}}0s"
    break
  fi
  sleep 10
done

# Load adapter
echo "Loading adapter..."
curl -s -X POST http://localhost:8001/v1/load_lora_adapter \\
  -H "Content-Type: application/json" \\
  -d '{{"lora_name": "adapter_b5", "lora_path": "{OUT_DIR}/adapter_b5"}}'
echo

# Score the reference sequence
python3 -c "
import json, requests
token_ids = json.load(open('{OUT_DIR}/run_a_step7b_logprobs.json'))['token_ids']

# Score with base model
r = requests.post('http://localhost:8001/v1/completions', json={{
    'model': '{INT4_MODEL}',
    'prompt': token_ids, 'max_tokens': 0, 'temperature': 0,
    'logprobs': 1, 'echo': True,
}}, timeout=120)
r.raise_for_status()
base_lp = r.json()['choices'][0]['logprobs']['token_logprobs']

# Score with adapter
r2 = requests.post('http://localhost:8001/v1/completions', json={{
    'model': 'adapter_b5',
    'prompt': token_ids, 'max_tokens': 0, 'temperature': 0,
    'logprobs': 1, 'echo': True,
}}, timeout=120)
r2.raise_for_status()
adapter_lp = r2.json()['choices'][0]['logprobs']['token_logprobs']

json.dump({{
    'vllm_base_logprobs': [x if x is not None else 0.0 for x in base_lp],
    'vllm_adapter_logprobs': [x if x is not None else 0.0 for x in adapter_lp],
}}, open('{OUT_DIR}/b5_vllm_logprobs.json', 'w'))
print(f'Saved vLLM logprobs (base: {{len(base_lp)}}, adapter: {{len(adapter_lp)}})')
"

# Stop vLLM
kill $VLLM_PID 2>/dev/null
wait $VLLM_PID 2>/dev/null
echo "vLLM stopped"
"""
    helper_path = f"{OUT_DIR}/b5_vllm_helper.sh"
    with open(helper_path, "w") as f:
        f.write(helper)
    os.chmod(helper_path, 0o755)
    print(f"  Wrote vLLM helper to {helper_path}")
    print("  Run it separately with: CUDA_VISIBLE_DEVICES=0 bash " + helper_path)
    print("  Then run: python3 " + OUT_DIR + "/b5_compare.py")

    # Write comparison script
    compare_script = f"""import json, numpy as np

OUT_DIR = "{OUT_DIR}"

# Load trainer logprobs (aligned: lp[i] = log P(token[i+1] | ...))
trainer = json.load(open(f"{{OUT_DIR}}/b5_trainer_logprobs.json"))["logprobs"]

# Load vLLM logprobs (raw: [0]=None/0.0, [i]= log P(token[i]|...))
vllm_data = json.load(open(f"{{OUT_DIR}}/b5_vllm_logprobs.json"))
vllm_adapter = vllm_data["vllm_adapter_logprobs"][1:]  # align: skip [0]

n = min(len(trainer), len(vllm_adapter))
valid = [i for i in range(n) if vllm_adapter[i] != 0.0]

a = np.array([trainer[i] for i in valid])
b = np.array([vllm_adapter[i] for i in valid])
diff = np.abs(a - b)

print(f"B5 comparison: trainer-INT4+LoRA vs vLLM-INT4+LoRA ({{len(valid)}} positions)")
print(f"  Mean |diff|: {{np.mean(diff):.6f}}")
print(f"  Max  |diff|: {{np.max(diff):.6f}}")
print(f"  B5: {{'PASS' if np.mean(diff) < 0.1 else 'FAIL'}} (mean={{np.mean(diff):.6f}})")
"""
    with open(f"{OUT_DIR}/b5_compare.py", "w") as f:
        f.write(compare_script)
    print(f"  Wrote comparison script to {OUT_DIR}/b5_compare.py")
else:
    print("  SKIPPED: B3 failed, cannot proceed")
