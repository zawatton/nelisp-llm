#!/usr/bin/env python3
"""Execute b13726 RobertaModel.modify_tensors on small tensor shapes."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "RobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(
    name="ReferenceBertModel", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="modify_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                                 ast.arg(arg="name"), ast.arg(arg="bid")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
            elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data_torch", ctx=ast.Load())],
            ctx=ast.Load())))], decorator_list=[])], decorator_list=[])
roberta = ast.ClassDef(name="ReferenceRobertaModel",
                       bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())],
                       keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, roberta], type_ignores=[])),
              str(SOURCE), "exec"), scope)
reference = scope["ReferenceRobertaModel"]().modify_tensors

class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        first, second = key
        assert second == slice(None)
        return FakeTensor(self.rows[first])

cases = []
for name in ["embeddings.position_embeddings.weight", "embeddings.word_embeddings.weight"]:
    for offset in [None, 0, 1, 2, 5, -1, -8]:
        cases.append({"name": f"hand-{len(cases)}", "tensor_name": name,
                      "position_offset": offset, "rows": [[1, 2], [3, 4], [5, 6], [7, 8]]})
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        rows = [[rng.randrange(-100, 101) for _ in range(rng.randrange(1, 6))]
                for _ in range(rng.randrange(0, 8))]
        cases.append({"name": f"seed-{seed}-{trial}",
                      "tensor_name": rng.choice(["embeddings.position_embeddings.weight",
                                                 "embeddings.position_embeddings.bias",
                                                 "other.weight"]),
                      "position_offset": rng.choice([None, *range(-3, 10)]),
                      "rows": rows})

for case in cases:
    tensor = FakeTensor(case["rows"])
    instance = scope["ReferenceRobertaModel"]()
    instance._position_offset = case["position_offset"]
    result = list(instance.modify_tensors(tensor, case["tensor_name"], None))
    case["expected"] = [[name, value.rows] for name, value in result]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} RoBERTa tensor-modification cases from b13726 source")
