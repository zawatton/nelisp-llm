#!/usr/bin/env python3
"""Generate a random one-layer LoRA adapter and pinned b13726 output."""
import json
from pathlib import Path
import subprocess
import sys
import torch
from safetensors.torch import save_file

root = Path(sys.argv[1])
base = root / "base"
base.mkdir(parents=True, exist_ok=True)
config = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
    "num_attention_heads": 2, "num_key_value_heads": 2,
    "max_position_embeddings": 64, "vocab_size": 32,
}
(base / "config.json").write_text(json.dumps(config))
for seed, projection in enumerate(("q", "k", "v", "o")):
    adapter = root / f"lora-{projection}"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": str(base), "r": 2, "lora_alpha": 4,
        "target_modules": [f"{projection}_proj"], "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
    }))
    torch.manual_seed(78231 + seed)
    save_file({
        f"base_model.model.model.layers.0.self_attn.{projection}_proj.lora_A.weight": torch.randn(2, 16),
        f"base_model.model.model.layers.0.self_attn.{projection}_proj.lora_B.weight": torch.randn(16, 2),
    }, str(adapter / "adapter_model.safetensors"))
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-{projection}.gguf"),
                    "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
print("generated pinned Llama F32 LoRA q/k/v/o cases")
