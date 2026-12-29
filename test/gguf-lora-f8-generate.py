#!/usr/bin/env python3
"""Generate all-byte-pattern Float8 LoRA reference cases with b13726."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import save_file


root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
base = root / "base"
base.mkdir(exist_ok=True)
(base / "config.json").write_text(json.dumps({
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
    "num_attention_heads": 2, "num_key_value_heads": 2,
    "max_position_embeddings": 64, "vocab_size": 32,
}))
raw = torch.from_numpy(np.arange(256, dtype=np.uint8).copy())
for label, directory, dtype in (("e4m3", "adapter-four", torch.float8_e4m3fn),
                                ("e5m2", "adapter-five", torch.float8_e5m2)):
    adapter = root / directory
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": str(base), "r": 16, "lora_alpha": 3.5,
        "target_modules": ["q_proj"], "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
    }))
    values = raw.view(dtype).reshape(16, 16)
    save_file({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": values,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": values.flip(0).clone(),
    }, str(adapter / "adapter_model.safetensors"))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([
            sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
            str(adapter), "--base", str(base), "--outfile",
            str(root / f"reference-{label}-{output_type}.gguf"),
            "--outtype", output_type,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for archive in ("zip", "legacy"):
        binary_adapter = root / f"adapter-bin-{directory.removeprefix('adapter-')}-{archive}"
        binary_adapter.mkdir(exist_ok=True)
        (binary_adapter / "adapter_config.json").write_text(
            (adapter / "adapter_config.json").read_text())
        torch.save({
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": values,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": values.flip(0).clone(),
        }, str(binary_adapter / "adapter_model.bin"),
            _use_new_zipfile_serialization=(archive == "zip"))
        for output_type in ("f32", "f16", "bf16", "q8_0"):
            command = [
                sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(binary_adapter), "--base", str(base), "--outfile",
                str(root / f"reference-bin-{label}-{archive}-{output_type}.gguf"),
                "--outtype", output_type,
            ]
            if archive == "zip":
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            else:
                result = subprocess.run(command, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
                if result.returncode == 0:
                    raise RuntimeError("b13726 unexpectedly accepted legacy Float8")
        if archive == "legacy":
            (root / f"reference-bin-{label}-legacy.rejected").write_text("rejected\n")
for label, dtype in (("e4m3fnuz", torch.float8_e4m3fnuz),
                     ("e5m2fnuz", torch.float8_e5m2fnuz)):
    values = raw.view(dtype).reshape(16, 16)
    for archive in ("zip", "legacy"):
        readable = "four" if label == "e4m3fnuz" else "five"
        adapter = root / f"adapter-bin-{readable}-fnuz-{archive}"
        adapter.mkdir(exist_ok=True)
        (adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": str(base), "r": 16, "lora_alpha": 3.5,
            "target_modules": ["q_proj"], "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
        }))
        torch.save({
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": values,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": values.flip(0).clone(),
        }, str(adapter / "adapter_model.bin"),
            _use_new_zipfile_serialization=(archive == "zip"))
        for output_type in ("f32", "f16", "bf16", "q8_0"):
            command = [
                sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(adapter), "--base", str(base), "--outfile",
                str(root / f"reference-bin-{label}-{archive}-{output_type}.gguf"),
                "--outtype", output_type,
            ]
            result = subprocess.run(command, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
            if archive == "zip" and result.returncode != 0:
                raise RuntimeError(f"b13726 rejected {label} ZIP input")
            if archive == "legacy" and result.returncode == 0:
                raise RuntimeError(f"b13726 unexpectedly accepted {label} legacy input")
        if archive == "legacy":
            (root / f"reference-bin-{label}-legacy.rejected").write_text("rejected\n")
print("generated E4M3/E5M2 safetensors and ZIP .bin outputs; checked FNUZ ZIP outputs and legacy rejections")
