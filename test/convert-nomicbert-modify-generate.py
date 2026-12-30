#!/usr/bin/env python3
"""Execute b13726 NomicBertModel.modify_tensors with small expert tensors."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))

def method(class_name, method_name):
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

base = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="modify_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                                 ast.arg(arg="name"), ast.arg(arg="bid")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
            elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data_torch", ctx=ast.Load())],
            ctx=ast.Load())))], decorator_list=[])], decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method("BertModel", "modify_tensors")], decorator_list=[])
nomic = ast.ClassDef(name="ReferenceNomicBertModel",
                     bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                     body=[method("NomicBertModel", "modify_tensors")], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, bert, nomic], type_ignores=[])),
              str(SOURCE), "exec"), scope)

class FakeTensor:
    def __init__(self, values, shape=None):
        self.values = list(values)
        self.shape = tuple(shape or (len(values),))

    def view(self, *shape):
        assert __import__("math").prod(shape) == len(self.values)
        return FakeTensor(self.values, shape)

    def transpose(self, first, second):
        dims = list(self.shape)
        dims[first], dims[second] = dims[second], dims[first]
        assert len(self.shape) == 3 and (first, second) == (1, 2)
        experts, inner, embedding = self.shape
        transposed = [self.values[expert * inner * embedding + row * embedding + col]
                      for expert in range(experts)
                      for col in range(embedding)
                      for row in range(inner)]
        return FakeTensor(transposed, dims)

cases = [
    {"name": "w1", "name_tensor": "layer.mlp.experts.mlp.w1", "num_experts": 2,
     "n_inner": 2, "n_embd": 3, "values": list(range(12))},
    {"name": "w2", "name_tensor": "layer.mlp.experts.mlp.w2", "num_experts": 2,
     "n_inner": 2, "n_embd": 3, "values": list(range(12))},
    {"name": "passthrough", "name_tensor": "layer.attention.weight", "num_experts": 2,
     "n_inner": 2, "n_embd": 3, "values": list(range(12))},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        experts, inner, embedding = rng.randrange(1, 5), rng.randrange(1, 5), rng.randrange(1, 5)
        kind = rng.choice(["w1", "w2", "plain", "both"])
        suffix = {"w1": "mlp.w1", "w2": "mlp.w2", "plain": "attention.q_proj",
                  "both": "mlp.w1_then_mlp.w2"}[kind]
        case = {"name": f"seed-{seed}-{trial}", "name_tensor": "layer.mlp.experts." + suffix,
                "num_experts": experts, "n_inner": inner, "n_embd": embedding,
                "values": [rng.randrange(-200, 201) for _ in range(experts * inner * embedding)]}
        if rng.random() < .4:
            case["num_local_experts"] = rng.randrange(1, 5)
            case["values"] = [rng.randrange(-200, 201) for _ in range(case["num_local_experts"] * inner * embedding)]
        cases.append(case)

for case in cases:
    hparams = {"n_inner": case["n_inner"], "n_embd": case["n_embd"],
               "num_experts": case["num_experts"]}
    if "num_local_experts" in case:
        hparams["num_local_experts"] = case["num_local_experts"]
    instance = scope["ReferenceNomicBertModel"]()
    instance.hparams = hparams
    instance.cls_out_labels = None
    instance.find_hparam = lambda keys: next(hparams[key] for key in keys if key in hparams)
    result = list(instance.modify_tensors(FakeTensor(case["values"]), case["name_tensor"], 3))
    case["expected"] = [[name, tensor.shape, tensor.values] for name, tensor in result]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NomicBERT tensor-modification cases from b13726 source")
