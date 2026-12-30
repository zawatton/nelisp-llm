#!/usr/bin/env python3
"""Execute b13726 BailingMoeModel.set_gguf_parameters."""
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
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeModel")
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
model = ast.ClassDef(name="ReferenceBailingMoeModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

required = {"hidden_size": 4096, "num_attention_heads": 32, "head_dim": None,
            "first_k_dense_replace": 2, "vocab_size": 32000, "moe_intermediate_size": 14336,
            "num_shared_experts": 1, "norm_topk_prob": True}
cases = [{"name": "derived-rope-dim", "hparams": required.copy()},
         {"name": "explicit-rope-dim", "hparams": {**required, "head_dim": 128}}]
for seed in range(64):
    rng = random.Random(seed)
    hp = {"hidden_size": rng.randrange(64, 8193), "num_attention_heads": rng.randrange(1, 128),
          "head_dim": rng.choice([None, 8, 16, 32, 64, 128]),
          "first_k_dense_replace": rng.randrange(0, 16), "vocab_size": rng.randrange(1024, 200000),
          "moe_intermediate_size": rng.randrange(64, 32769), "num_shared_experts": rng.randrange(0, 9),
          "norm_topk_prob": rng.choice([True, False])}
    cases.append({"name": f"seed-{seed}", "hparams": hp})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    instance = scope["ReferenceBailingMoeModel"]()
    instance.hparams = case["hparams"]
    instance.gguf_writer = Writer()
    instance.set_gguf_parameters()
    case["expected"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoe GGUF metadata cases from b13726")
