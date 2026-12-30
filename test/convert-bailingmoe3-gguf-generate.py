#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model GGUF validation and writer calls."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in ("set_gguf_parameters", "is_full_attention")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=methods, decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

def base_hp():
    return {"no_kda_lora": True, "kda_safe_gate": True, "gated_attention_proj_granularity_type": "head_wise",
            "num_hidden_layers": 4, "layer_group_size": 2, "vocab_size": 32000,
            "short_conv_kernel_size": 4, "head_dim": 128, "kda_lower_bound": 1e-5,
            "kv_lora_rank": 32, "qk_nope_head_dim": 64, "qk_rope_head_dim": 32,
            "v_head_dim": 64, "moe_intermediate_size": 8192,
            "moe_shared_expert_intermediate_size": 2048, "num_shared_experts": 1,
            "first_k_dense_replace": 2, "routed_scaling_factor": 1.0, "norm_topk_prob": True}

cases = [
    {"name": "default-optionals", "hparams": base_hp(), "block_count": 4, "no_mtp": False},
    {"name": "q-lora-clamps-nextn", "hparams": {**base_hp(), "q_lora_rank": 32,
        "expert_swiglu_limit_list": [4.0, None], "share_expert_swiglu_limit_list": [2.0, 3.0, 4.0, 5.0, 6.0],
        "num_nextn_predict_layers": 2}, "block_count": 6, "no_mtp": False},
    {"name": "no-mtp", "hparams": {**base_hp(), "num_nextn_predict_layers": 2}, "block_count": 4, "no_mtp": True},
    {"name": "reject-kda-lora", "hparams": {**base_hp(), "no_kda_lora": False}, "block_count": 4, "no_mtp": False},
    {"name": "reject-unsafe-gate", "hparams": {**base_hp(), "kda_safe_gate": False}, "block_count": 4, "no_mtp": False},
    {"name": "reject-granularity", "hparams": {**base_hp(), "gated_attention_proj_granularity_type": "group_wise"},
     "block_count": 4, "no_mtp": False},
]
for seed in range(64):
    rng = random.Random(seed)
    hp = base_hp()
    hp.update({"num_hidden_layers": rng.randrange(0, 65), "layer_group_size": rng.randrange(1, 17),
               "kv_lora_rank": rng.randrange(1, 257), "qk_nope_head_dim": rng.randrange(1, 257),
               "qk_rope_head_dim": rng.randrange(1, 129), "head_dim": rng.randrange(1, 257),
               "v_head_dim": rng.randrange(1, 257), "num_shared_experts": rng.randrange(0, 9)})
    if rng.choice([True, False]): hp["q_lora_rank"] = rng.randrange(1, 257)
    if rng.choice([True, False]):
        hp["expert_swiglu_limit_list"] = [rng.choice([None, 0.0, 1.5, "2.5"]) for _ in range(rng.randrange(0, 10))]
    if rng.choice([True, False]):
        hp["share_expert_swiglu_limit_list"] = [rng.choice([None, 0.0, 3.5]) for _ in range(rng.randrange(0, 10))]
    if rng.choice([True, False]): hp["num_nextn_predict_layers"] = rng.randrange(0, 5)
    nextn = hp.get("num_nextn_predict_layers", 0) or 0
    no_mtp = rng.choice([True, False])
    cases.append({"name": f"seed-{seed}", "hparams": hp,
                  "block_count": hp["num_hidden_layers"] + (0 if no_mtp else nextn), "no_mtp": no_mtp})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.hparams = case["hparams"]
    instance.block_count = case["block_count"]
    instance.no_mtp = case["no_mtp"]
    instance.gguf_writer = Writer()
    try:
        instance.set_gguf_parameters()
        case["expected"] = calls
        case["expected_hparams"] = instance.hparams
    except ValueError as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 GGUF cases from b13726")
