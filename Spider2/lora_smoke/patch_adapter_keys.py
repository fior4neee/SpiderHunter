"""Patch adapter weight keys to match vLLM's multimodal model module paths.

PEFT saves keys as: base_model.model.model.layers.N.*.lora_{A,B}.weight
After vLLM strips 'base_model.model.', it gets: model.layers.N.*
But vLLM's Qwen3_5ForConditionalGeneration has them at: language_model.model.layers.N.*

This script adds the 'language_model.' prefix so the keys become:
  base_model.model.language_model.model.layers.N.*.lora_{A,B}.weight
Which after stripping gives: language_model.model.layers.N.*
"""
import os
import sys
import json
import shutil
import safetensors.torch as st

OUT_DIR = "/workspace/lora_smoke"

for adapter_name in ["adapter_a", "adapter_b"]:
    adapter_dir = os.path.join(OUT_DIR, adapter_name)
    weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    config_path = os.path.join(adapter_dir, "adapter_config.json")

    # Backup originals
    backup_dir = os.path.join(OUT_DIR, f"{adapter_name}_original")
    if not os.path.exists(backup_dir):
        shutil.copytree(adapter_dir, backup_dir)
        print(f"Backed up {adapter_name} to {backup_dir}")

    # Load and rename keys
    tensors = st.load_file(weights_path)
    new_tensors = {}
    for key, value in tensors.items():
        # base_model.model.model.layers.* -> base_model.model.language_model.model.layers.*
        new_key = key.replace("base_model.model.model.", "base_model.model.language_model.model.")
        new_tensors[new_key] = value

    # Verify the rename
    old_sample = list(tensors.keys())[0]
    new_sample = list(new_tensors.keys())[0]
    print(f"\n{adapter_name}:")
    print(f"  Before: {old_sample}")
    print(f"  After:  {new_sample}")
    print(f"  Keys: {len(new_tensors)}")

    # Save patched weights
    st.save_file(new_tensors, weights_path)
    print(f"  Saved patched weights to {weights_path}")

print("\nDone. Adapters patched for multimodal model paths.")
