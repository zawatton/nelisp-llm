#!/usr/bin/env python3
"""Execute b13726 BailingMoeV2Model.set_gguf_parameters."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV2Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]), body=[ast.Pass()],
                    decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV2Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

def base_hparams():
    return {"hidden_size": 4096, "num_attention_heads": 32, "head_dim": None,
            "first_k_dense_replace": 2, "vocab_size": 32000, "moe_intermediate_size": 14336,
            "num_shared_experts": 2, "norm_topk_prob": True, "routed_scaling_factor": 1.25}

cases = [{"name": "defaults", "hparams": base_hparams(), "partial": None},
         {"name": "explicit-shared-width-and-factor", "hparams": {**base_hparams(),
             "head_dim": 128, "moe_shared_expert_intermediate_size": 4096,
             "num_nextn_predict_layers": 2}, "partial": 0.75},
         {"name": "nextn-zero", "hparams": {**base_hparams(), "num_nextn_predict_layers": 0}, "partial": 1.0}]
for seed in range(64):
    rng = random.Random(seed)
    hp = {"hidden_size": rng.randrange(64, 8193), "num_attention_heads": rng.randrange(1, 128),
          "head_dim": rng.choice([None, 8, 16, 32, 64, 128]),
          "first_k_dense_replace": rng.randrange(0, 16), "vocab_size": rng.randrange(1024, 200000),
          "moe_intermediate_size": rng.randrange(64, 32769), "num_shared_experts": rng.randrange(0, 9),
          "norm_topk_prob": rng.choice([True, False]), "routed_scaling_factor": rng.random() * 4}
    if rng.choice([True, False]): hp["moe_shared_expert_intermediate_size"] = rng.randrange(1, 16384)
    if rng.choice([True, False]): hp["num_nextn_predict_layers"] = rng.randrange(0, 6)
    cases.append({"name": f"seed-{seed}", "hparams": hp, "partial": rng.choice([None, 0.25, 0.5, 0.75, 1.0])})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    instance = scope["ReferenceBailingMoeV2Model"]()
    instance.hparams = case["hparams"]
    instance.rope_parameters = {} if case["partial"] is None else {"partial_rotary_factor": case["partial"]}
    instance.gguf_writer = Writer()
    instance.set_gguf_parameters()
    case["expected"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV2 GGUF metadata cases from b13726")
