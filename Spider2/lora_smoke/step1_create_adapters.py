"""Step 1: Create two throwaway LoRA adapters with random (non-zero) weights."""
import os
import sys
import torch
import gc

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

BASE_MODEL = "Qwen/Qwen3.8-27B"
OUT_DIR = "/workspace/lora_smoke"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    init_lora_weights=False,
)

for adapter_name, seed in [("adapter_a", 42), ("adapter_b", 123)]:
    print(f"\n=== Creating {adapter_name} (seed={seed}) ===")
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    save_path = os.path.join(OUT_DIR, adapter_name)
    model.save_pretrained(save_path)
    print(f"Saved to {save_path}")
    print(f"Files: {os.listdir(save_path)}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

print("\n=== Done. Both adapters created. ===")
print(f"adapter_a: {os.path.join(OUT_DIR, 'adapter_a')}")
print(f"adapter_b: {os.path.join(OUT_DIR, 'adapter_b')}")
