#!/usr/bin/env python3
"""Execute the reference Beam modify_tensors shape checks."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/beam.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BeamModel")
method = copy.deepcopy(next(n for n in klass.body if isinstance(n, ast.FunctionDef)
                            and n.name == "modify_tensors"))
method.returns = None
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None

class StripFinalSuperYield(ast.NodeTransformer):
    def visit_Expr(self, node):
        value = node.value
        if (isinstance(value, ast.YieldFrom) and isinstance(value.value, ast.Call)
                and isinstance(value.value.func, ast.Attribute)
                and value.value.func.attr == "modify_tensors"
                and isinstance(value.value.func.value, ast.Call)
                and isinstance(value.value.func.value.func, ast.Name)
                and value.value.func.value.func.id == "super"):
            return ast.Return(value=None)
        return self.generic_visit(node)

method = StripFinalSuperYield().visit(method)
module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
source_method = scope["modify_tensors"]

hand = [
    ("model.layers.0.self_attn.gate_proj.bias", (4,), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 32, "num_experts": 8}),
    ("model.layers.0.self_attn.gate_proj.bias", (3,), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 32, "num_experts": 8}),
    ("model.layers.0.self_attn.gate_proj.weight", (32, 64), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 8}),
    ("model.layers.0.self_attn.gate_proj.weight", (31, 64), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 8}),
    ("model.layers.0.mlp.gate.e_score_correction.bias", (8,), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 8}),
    ("model.layers.0.self_attn.q_norm.weight", (8,), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 8}),
    ("model.layers.0.self_attn.k_norm.weight", (9,), 0, 0,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 8}),
    ("model.layers.0.mlp.experts.0.up_proj.weight", (2, 2), 0, 1,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 128}),
    ("model.layers.1.mlp.experts.0.up_proj.weight", (2, 2), 1, 1,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 128}),
    ("model.layers.0.self_attn.v_proj.weight", (17, 19), 0, 1,
     {"num_attention_heads": 4, "head_dim": 8, "hidden_size": 64, "num_experts": 8}),
]
cases = [(f"hand-{i}", name, shape, bid, dense, hp)
         for i, (name, shape, bid, dense, hp) in enumerate(hand)]

names = ["model.layers.0.self_attn.gate_proj.bias",
         "model.layers.0.self_attn.gate_proj.weight",
         "model.layers.0.mlp.gate.e_score_correction.bias",
         "model.layers.0.self_attn.q_norm.weight",
         "model.layers.0.self_attn.k_norm.weight",
         "model.layers.0.self_attn.v_proj.weight",
         "model.layers.0.mlp.experts.0.up_proj.weight"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        n_heads = rng.choice([1, 2, 4, 8, 16])
        head_dim = rng.choice([4, 8, 16, 32, 64])
        hidden = rng.choice([16, 32, 64, 128, 256])
        experts = rng.choice([2, 4, 8, 16, 64])
        hp = {"num_attention_heads": n_heads, "head_dim": head_dim,
              "hidden_size": hidden, "num_experts": experts}
        kind = rng.choice(names)
        if kind.endswith("gate_proj.bias"):
            good = (n_heads,)
        elif kind.endswith("gate_proj.weight"):
            good = (n_heads * head_dim, hidden)
        elif kind.endswith("e_score_correction.bias"):
            good = (experts,)
        elif kind.endswith(("q_norm.weight", "k_norm.weight")):
            good = (head_dim,)
        else:
            good = (rng.randrange(1, 32), rng.randrange(1, 32))
        shape = good if rng.random() < 0.6 else rng.choice([
            (), (0,), (1,), (head_dim, 1), (hidden, hidden + 1), (experts + 1,),
            (n_heads * head_dim + 1, hidden), (n_heads + 1,)
        ])
        dense = rng.randrange(0, 5)
        bid = rng.randrange(0, 5)
        cases.append((f"seed-{seed}-{trial}", kind, shape, bid, dense, hp))

results = []
class Tensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

for case_name, name, shape, bid, dense, hparams in cases:
    model = type("Model", (), {})()
    model.hparams = dict(hparams, num_hidden_layers=8)
    model._n_dense_lead = dense
    model._experts = {}
    model.block_count = 8
    try:
        result = source_method(model, Tensor(shape), name, bid)
        if result is not None:
            list(result)
        expected = {"error": None}
    except AssertionError as error:
        expected = {"error": str(error)}
    except ValueError as error:
        expected = {"error": str(error)}
    results.append({"name": case_name, "tensor_name": name, "shape": shape,
                    "block_id": bid, "dense_leading_count": dense,
                    "hparams": hparams, "expected": expected})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Beam tensor-shape cases from b13726 source")
