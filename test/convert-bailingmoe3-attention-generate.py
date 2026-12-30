#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model.is_full_attention."""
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
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "is_full_attention"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
fake = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[fake], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = []
for layers in (0, 1, 2, 7, 8, 9, 16, 17, 32):
    for group in (1, 2, 3, 4, 8):
        for block in (-1, 0, max(0, layers - 1), layers, layers + 1):
            cases.append({"name": f"layers-{layers}-group-{group}-block-{block}",
                          "layers": layers, "group": group, "block": block})
for seed in range(64):
    rng = random.Random(seed)
    layers = rng.randrange(0, 257)
    group = rng.randrange(1, 33)
    block = rng.randrange(-2, layers + 4)
    cases.append({"name": f"seed-{seed}", "layers": layers, "group": group, "block": block})

for case in cases:
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.hparams = {"num_hidden_layers": case["layers"], "layer_group_size": case["group"]}
    case["expected"] = instance.is_full_attention(case["block"])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 attention-pattern cases from b13726")
