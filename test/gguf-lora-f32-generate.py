#!/usr/bin/env python3
"""Generate a random one-layer LoRA adapter and pinned b13726 output."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import torch
from safetensors.torch import save_file

root = Path(sys.argv[1])
base = root / "base"
base.mkdir(parents=True, exist_ok=True)
config = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 16, "intermediate_size": 64, "num_hidden_layers": 1,
    "num_attention_heads": 2, "num_key_value_heads": 2,
    "max_position_embeddings": 64, "vocab_size": 32,
}
(base / "config.json").write_text(json.dumps(config))
projections = (("q", "self_attn", "q"), ("k", "self_attn", "k"),
              ("v", "self_attn", "v"), ("o", "self_attn", "o"),
              ("gate", "mlp", "gate"), ("up", "mlp", "up"),
              ("down", "mlp", "down"))
for seed, (label, section, projection) in enumerate(projections):
    adapter = root / f"lora-{label}"
    rank = (1, 2, 4, 3, 8, 5, 7)[seed]
    alpha = rank + 0.5
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": str(base), "r": rank, "lora_alpha": alpha,
        "target_modules": [f"{projection}_proj"], "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
    }))
    torch.manual_seed(78231 + seed)
    input_size = 64 if projection == "down" else 16
    output_size = 64 if section == "mlp" and projection != "down" else 16
    save_file({
        f"base_model.model.model.layers.0.{section}.{projection}_proj.lora_A.weight": torch.randn(rank, input_size),
        f"base_model.model.model.layers.0.{section}.{projection}_proj.lora_B.weight": torch.randn(output_size, rank),
    }, str(adapter / "adapter_model.safetensors"))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(adapter), "--base", str(base),
                        "--outfile", str(root / f"reference-{projection}-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
adapter = root / "lora-half"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 1, "lora_alpha": 1.5,
    "target_modules": ["q_proj"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91721)
save_file({
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(1, 16).half(),
    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 1).half(),
}, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-half-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
adapter = root / "lora-bfloat"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 1, "lora_alpha": 2.25,
    "target_modules": ["q_proj"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91722)
save_file({
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(1, 16).to(torch.bfloat16),
    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 1).to(torch.bfloat16),
}, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-bfloat-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

adapter = root / "lora-double"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 2, "lora_alpha": 2.25,
    "target_modules": ["q_proj"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91723)
save_file({
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(2, 16, dtype=torch.float64),
    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 2, dtype=torch.float64),
}, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-double-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

adapter = root / "lora-multi"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 1, "lora_alpha": 3.5,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
multi = {}
torch.manual_seed(91724)
for rank, projection in enumerate(("q", "k", "v", "o", "gate", "up", "down"), 1):
    section = "mlp" if projection in ("gate", "up", "down") else "self_attn"
    input_size = 64 if projection == "down" else 16
    output_size = 64 if projection in ("gate", "up") else 16
    multi[f"base_model.model.model.layers.0.{section}.{projection}_proj.lora_A.weight"] = torch.randn(rank, input_size, dtype=torch.float64)
    multi[f"base_model.model.model.layers.0.{section}.{projection}_proj.lora_B.weight"] = torch.randn(output_size, rank, dtype=torch.float64)
save_file(multi, str(adapter / "adapter_model.safetensors"))
lm_head = root / "lora-lm-head"
lm_head.mkdir(parents=True, exist_ok=True)
(lm_head / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 3, "lora_alpha": 4.25,
    "target_modules": ["lm_head"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91726)
save_file({
    "base_model.model.lm_head.lora_A.weight": torch.randn(3, 16, dtype=torch.float64),
    "base_model.model.lm_head.lora_B.weight": torch.randn(32, 3, dtype=torch.float64),
}, str(lm_head / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(lm_head), "--base", str(base),
                    "--outfile", str(root / f"reference-lm-head-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
sharded_adapter = root / "sharded" / "lora-multi"
sharded_adapter.mkdir(parents=True, exist_ok=True)
(sharded_adapter / "adapter_config.json").write_text(
    (adapter / "adapter_config.json").read_text())
shard_a = {name: tensor for name, tensor in multi.items() if ".lora_A." in name}
shard_b = {name: tensor for name, tensor in multi.items() if ".lora_B." in name}
save_file(shard_a, str(sharded_adapter / "adapter_model-00001-of-00002.safetensors"))
save_file(shard_b, str(sharded_adapter / "adapter_model-00002-of-00002.safetensors"))
(sharded_adapter / "adapter_model.safetensors.index.json").write_text(json.dumps({
    "metadata": {"total_size": sum(t.numel() * t.element_size() for t in multi.values())},
    "weight_map": {
        **{name: "adapter_model-00001-of-00002.safetensors" for name in shard_a},
        **{name: "adapter_model-00002-of-00002.safetensors" for name in shard_b},
    },
}))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-multi-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

for family, architecture in (("qwen2", "Qwen2ForCausalLM"),
                             ("qwen3", "Qwen3ForCausalLM"),
                             ("gemma", "GemmaForCausalLM"),
                             ("gemma2", "Gemma2ForCausalLM"),
                             ("gemma3", "Gemma3ForCausalLM"),
                             ("gemma3n", "Gemma3nForCausalLM")):
    family_base = root / f"base-{family}"
    family_base.mkdir(exist_ok=True)
    family_config = dict(config, model_type=family, architectures=[architecture], head_dim=8)
    if family in ("gemma3", "gemma3n"):
        family_config.update({"sliding_window": 32, "query_pre_attn_scalar": 8})
    (family_base / "config.json").write_text(json.dumps(family_config))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(adapter), "--base", str(family_base),
                        "--outfile", str(root / f"reference-{family}-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(lm_head), "--base", str(family_base),
                        "--outfile", str(root / f"reference-{family}-lm-head-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)

qwen2_moe_base = root / "base-qwen2-moe"
qwen2_moe_base.mkdir(exist_ok=True)
qwen2_moe_config = dict(config, model_type="qwen2_moe",
                        architectures=["Qwen2MoeForCausalLM"], head_dim=8,
                        num_experts=2, num_experts_per_tok=1,
                        moe_intermediate_size=64)
(qwen2_moe_base / "config.json").write_text(json.dumps(qwen2_moe_config))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(root / "lora-q"), "--base", str(qwen2_moe_base),
                    "--outfile", str(root / f"reference-qwen2-moe-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

qwen3_moe_base = root / "base-qwen3-moe"
qwen3_moe_base.mkdir(exist_ok=True)
qwen3_moe_config = dict(config, model_type="qwen3_moe",
                        architectures=["Qwen3MoeForCausalLM"], head_dim=8,
                        num_experts=2, num_experts_per_tok=1,
                        moe_intermediate_size=64)
(qwen3_moe_base / "config.json").write_text(json.dumps(qwen3_moe_config))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(root / "lora-q"), "--base", str(qwen3_moe_base),
                    "--outfile", str(root / f"reference-qwen3-moe-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

gemma3_base = root / "base-gemma3"
gemma3_base.mkdir(exist_ok=True)
gemma3_config = dict(config, model_type="gemma3",
                     architectures=["Gemma3ForCausalLM"], head_dim=8,
                     sliding_window=32, query_pre_attn_scalar=8)
(gemma3_base / "config.json").write_text(json.dumps(gemma3_config))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(root / "lora-q"), "--base", str(gemma3_base),
                    "--outfile", str(root / f"reference-gemma3-qonly-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

gemma3n_base = root / "base-gemma3n"
gemma3n_base.mkdir(exist_ok=True)
gemma3n_config = dict(config, model_type="gemma3n",
                      architectures=["Gemma3nForCausalLM"], head_dim=8,
                      sliding_window=32, query_pre_attn_scalar=8)
(gemma3n_base / "config.json").write_text(json.dumps(gemma3n_config))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(root / "lora-q"), "--base", str(gemma3n_base),
                    "--outfile", str(root / f"reference-gemma3n-qonly-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

adapter = root / "lora-embedding"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 2, "lora_alpha": 3.0,
    "target_modules": ["embed_tokens"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91725)
save_file({
    "base_model.model.model.embed_tokens.lora_embedding_A": torch.randn(2, 32),
    "base_model.model.model.embed_tokens.lora_embedding_B": torch.randn(16, 2),
}, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-embedding-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

bin_embedding = root / "lora-embedding-bin"
bin_embedding.mkdir(exist_ok=True)
(bin_embedding / "adapter_config.json").write_text(
    (root / "lora-embedding" / "adapter_config.json").read_text())
torch.manual_seed(91725)
torch.save({
    "base_model.model.model.embed_tokens.lora_embedding_A": torch.randn(2, 32),
    "base_model.model.model.embed_tokens.lora_embedding_B": torch.randn(16, 2),
}, bin_embedding / "adapter_model.bin")
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(bin_embedding), "--base", str(base),
                    "--outfile", str(root / f"reference-embedding-bin-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

adapter = root / "lora-norm"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 2, "lora_alpha": 3.25,
    "target_modules": ["q_proj"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91726)
save_file({
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(2, 16),
    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 2),
    "base_model.model.model.layers.0.input_layernorm.weight": torch.randn(16),
    "base_model.model.model.layers.0.post_attention_layernorm.weight": torch.randn(16),
}, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(base),
                    "--outfile", str(root / f"reference-norm-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

phi3_base = root / "base-phi3"
phi3_base.mkdir(exist_ok=True)
phi3_config = dict(config, model_type="phi3", architectures=["Phi3ForCausalLM"], head_dim=8)
(phi3_base / "config.json").write_text(json.dumps(phi3_config))
adapter = root / "lora-phi3-q"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(phi3_base), "r": 1, "lora_alpha": 3.75,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91727)
phi3_tensors = {}
for rank, projection in enumerate(("q", "k", "v", "o"), 1):
    phi3_tensors[f"base_model.model.model.layers.0.self_attn.{projection}_proj.lora_A.weight"] = torch.randn(rank, 16, dtype=torch.float64)
    phi3_tensors[f"base_model.model.model.layers.0.self_attn.{projection}_proj.lora_B.weight"] = torch.randn(16, rank, dtype=torch.float64)
save_file(phi3_tensors, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(phi3_base),
                    "--outfile", str(root / f"reference-phi3-q-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
for projection in ("up", "down"):
    adapter = root / f"lora-phi3-{projection}"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text((root / "lora-phi3-q" / "adapter_config.json").read_text())
    torch.manual_seed(91750 + len(projection))
    save_file({
        f"model.layers.0.mlp.{projection}_proj.lora_A.weight": torch.randn(3, 16),
        f"model.layers.0.mlp.{projection}_proj.lora_B.weight": torch.randn(16, 3),
    }, str(adapter / "adapter_model.safetensors"))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(adapter), "--base", str(phi3_base),
                        "--outfile", str(root / f"reference-phi3-{projection}-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)

phi2_base = root / "base-phi2"
phi2_base.mkdir(exist_ok=True)
phi2_config = dict(config, model_type="phi", architectures=["PhiForCausalLM"])
(phi2_base / "config.json").write_text(json.dumps(phi2_config))
adapter = root / "lora-phi2-q"
adapter.mkdir(parents=True, exist_ok=True)
(adapter / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(phi2_base), "r": 3, "lora_alpha": 4.25,
    "target_modules": ["q_proj"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(91728)
save_file({
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(3, 16, dtype=torch.float64),
    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 3, dtype=torch.float64),
}, str(adapter / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(adapter), "--base", str(phi2_base),
                    "--outfile", str(root / f"reference-phi2-q-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
for projection in ("k", "v", "o"):
    adapter = root / f"lora-phi2-{projection}"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text((root / "lora-phi2-q" / "adapter_config.json").read_text())
    torch.manual_seed(91729 + (ord(projection) - ord("a")))
    save_file({
        f"model.layers.0.self_attn.{projection}_proj.lora_A.weight": torch.randn(3, 8),
        f"model.layers.0.self_attn.{projection}_proj.lora_B.weight": torch.randn(8, 3),
    }, str(adapter / "adapter_model.safetensors"))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(adapter), "--base", str(phi2_base),
                        "--outfile", str(root / f"reference-phi2-{projection}-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
for projection in ("fc1", "fc2"):
    adapter = root / f"lora-phi2-{projection}"
    adapter.mkdir(exist_ok=True)
    (adapter / "adapter_config.json").write_text((root / "lora-phi2-q" / "adapter_config.json").read_text())
    torch.manual_seed(91740 + (ord(projection[-1]) - ord("0")))
    save_file({
        f"model.layers.0.mlp.{projection}.lora_A.weight": torch.randn(3, 8),
        f"model.layers.0.mlp.{projection}.lora_B.weight": torch.randn(8, 3),
    }, str(adapter / "adapter_model.safetensors"))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(adapter), "--base", str(phi2_base),
                        "--outfile", str(root / f"reference-phi2-{projection}-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
bin_adapter = root / "lora-phi2-bin"
bin_adapter.mkdir(exist_ok=True)
(bin_adapter / "adapter_config.json").write_text(
    (root / "lora-phi2-q" / "adapter_config.json").read_text())
torch.manual_seed(91741)
torch.save({
    "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(3, 8),
    "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(8, 3),
}, bin_adapter / "adapter_model.bin")
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(bin_adapter), "--base", str(phi2_base),
                "--outfile", str(root / "reference-phi2-bin-f32.gguf"),
                "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
compressed_bin_adapter = root / "lora-phi2-bin-compressed"
compressed_bin_adapter.mkdir(exist_ok=True)
(compressed_bin_adapter / "adapter_config.json").write_text(
    (root / "lora-phi2-q" / "adapter_config.json").read_text())
with zipfile.ZipFile(bin_adapter / "adapter_model.bin") as source:
    with zipfile.ZipFile(compressed_bin_adapter / "adapter_model.bin", "w",
                         compression=zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            target.writestr(item.filename, source.read(item.filename),
                            compress_type=zipfile.ZIP_DEFLATED)
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(compressed_bin_adapter), "--base", str(phi2_base),
                "--outfile", str(root / "reference-phi2-bin-compressed-f32.gguf"),
                "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
legacy_bin_adapter = root / "lora-phi2-bin-legacy"
legacy_bin_adapter.mkdir(exist_ok=True)
(legacy_bin_adapter / "adapter_config.json").write_text(
    (root / "lora-phi2-q" / "adapter_config.json").read_text())
torch.save(torch.load(bin_adapter / "adapter_model.bin", weights_only=True),
           legacy_bin_adapter / "adapter_model.bin",
           _use_new_zipfile_serialization=False)
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(legacy_bin_adapter), "--base", str(phi2_base),
                "--outfile", str(root / "reference-phi2-bin-legacy-f32.gguf"),
                "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
for source_name, source_dtype in (("f16", torch.float16),
                                  ("bf16", torch.bfloat16),
                                  ("f64", torch.float64)):
    typed_adapter = root / f"lora-phi2-bin-{source_name}"
    typed_adapter.mkdir(exist_ok=True)
    (typed_adapter / "adapter_config.json").write_text(
        (root / "lora-phi2-q" / "adapter_config.json").read_text())
    torch.manual_seed(91742 + len(source_name))
    typed_state = {
        "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(3, 8, dtype=source_dtype),
        "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(8, 3, dtype=source_dtype),
    }
    torch.save(typed_state, typed_adapter / "adapter_model.bin")
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(typed_adapter), "--base", str(phi2_base),
                    "--outfile", str(root / f"reference-phi2-bin-{source_name}-f32.gguf"),
                    "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    legacy_typed_adapter = root / f"lora-phi2-bin-{source_name}-legacy"
    legacy_typed_adapter.mkdir(exist_ok=True)
    (legacy_typed_adapter / "adapter_config.json").write_text(
        (root / "lora-phi2-q" / "adapter_config.json").read_text())
    torch.save(typed_state, legacy_typed_adapter / "adapter_model.bin",
               _use_new_zipfile_serialization=False)
multi_bin_adapter = root / "lora-phi2-bin-multi"
multi_bin_adapter.mkdir(exist_ok=True)
(multi_bin_adapter / "adapter_config.json").write_text(
    (root / "lora-phi2-q" / "adapter_config.json").read_text())
torch.manual_seed(91748)
torch.save({
    "model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(3, 8),
    "model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(8, 3),
    "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(3, 8),
    "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(8, 3),
}, multi_bin_adapter / "adapter_model.bin")
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(multi_bin_adapter), "--base", str(phi2_base),
                "--outfile", str(root / "reference-phi2-bin-multi-f32.gguf"),
                "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
strided_bin_adapter = root / "lora-phi2-bin-strided"
strided_bin_adapter.mkdir(exist_ok=True)
(strided_bin_adapter / "adapter_config.json").write_text(
    (root / "lora-phi2-q" / "adapter_config.json").read_text())
torch.manual_seed(91749)
torch.save({
    "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 3).t(),
    "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(8, 3),
}, strided_bin_adapter / "adapter_model.bin")
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(strided_bin_adapter), "--base", str(phi2_base),
                "--outfile", str(root / "reference-phi2-bin-strided-f32.gguf"),
                "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
adapter = root / "lora-phi2-alora"
adapter.mkdir(exist_ok=True)
alora_config = json.loads((root / "lora-phi2-q" / "adapter_config.json").read_text())
alora_config["alora_invocation_tokens"] = [1, 7, 33]
(adapter / "adapter_config.json").write_text(json.dumps(alora_config))
torch.manual_seed(91739)
save_file({
    "model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(3, 8),
    "model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(8, 3),
}, str(adapter / "adapter_model.safetensors"))
subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                str(adapter), "--base", str(phi2_base),
                "--outfile", str(root / "reference-phi2-alora-f32.gguf"),
                "--outtype", "f32"], check=True, stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL)
mistral_base = root / "base-mistral"
mistral_base.mkdir(parents=True, exist_ok=True)
mistral_config = dict(config)
mistral_config["architectures"] = ["MistralForCausalLM"]
mistral_config["model_type"] = "mistral"
(mistral_base / "config.json").write_text(json.dumps(mistral_config))
for seed, projection in enumerate(("q", "k", "v", "o", "gate", "up", "down")):
    adapter = root / f"mistral-{projection}"
    adapter.mkdir(parents=True, exist_ok=True)
    rank = seed + 2
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": str(mistral_base), "r": rank,
        "lora_alpha": rank + 0.25, "target_modules": [f"{projection}_proj"],
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
    }))
    torch.manual_seed(99101 + seed)
    section = "mlp" if projection in ("gate", "up", "down") else "self_attn"
    input_size = 64 if projection == "down" else 16
    output_size = 64 if projection in ("gate", "up") else 16
    save_file({
        f"base_model.model.model.layers.0.{section}.{projection}_proj.lora_A.weight": torch.randn(rank, input_size),
        f"base_model.model.model.layers.0.{section}.{projection}_proj.lora_B.weight": torch.randn(output_size, rank),
    }, str(adapter / "adapter_model.safetensors"))
    for output_type in ("f32", "f16", "bf16", "q8_0"):
        subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                        str(adapter), "--base", str(mistral_base),
                        "--outfile", str(root / f"reference-mistral-{projection}-{output_type}.gguf"),
                        "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
lm_head = root / "lora-lm-head"
lm_head.mkdir(exist_ok=True)
(lm_head / "adapter_config.json").write_text(json.dumps({
    "base_model_name_or_path": str(base), "r": 3, "lora_alpha": 4.5,
    "target_modules": ["lm_head"], "peft_type": "LORA", "task_type": "CAUSAL_LM",
}))
torch.manual_seed(602319)
save_file({
    "base_model.model.lm_head.lora_A.weight": torch.randn(3, 16),
    "base_model.model.lm_head.lora_B.weight": torch.randn(32, 3),
}, str(lm_head / "adapter_model.safetensors"))
for output_type in ("f32", "f16", "bf16", "q8_0"):
    subprocess.run([sys.executable, "/tmp/llama-ref/src/convert_lora_to_gguf.py",
                    str(lm_head), "--base", str(base),
                    "--outfile", str(root / f"reference-lm-head-{output_type}.gguf"),
                    "--outtype", output_type], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

print("generated pinned Llama/Mistral/Qwen2/Qwen3/Gemma/Phi-2/Phi-3 LoRA, lm_head, embeddings, norms, sharded pairs, and F32/F16/BF16/Q8_0 outputs")
