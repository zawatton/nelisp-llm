#!/usr/bin/env python3
"""Execute b13726 Beam expert accumulation for varied tensor stream orders."""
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

# Keep the final yield-from and provide a small parent implementation below.
parent = ast.ClassDef(name="ReferenceParent", bases=[], keywords=[], body=[
    ast.FunctionDef(
        name="modify_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data"),
                                                  ast.arg(arg="name"), ast.arg(arg="bid")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
            elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data", ctx=ast.Load())],
            ctx=ast.Load())))],
        decorator_list=[]),
], decorator_list=[])
beam = ast.ClassDef(name="ReferenceBeamModel",
                    bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, beam], type_ignores=[]))

class Tensor:
    def __init__(self, value):
        self.value = value
        self.shape = (1,)

class Torch:
    @staticmethod
    def stack(items, dim=0):
        assert dim == 0
        return [item.value for item in items]

scope = {"torch": Torch}
exec(compile(module, str(SOURCE), "exec"), scope)
source_method = scope["ReferenceBeamModel"].modify_tensors

def expert_name(block, expert, projection):
    return f"model.layers.{block}.mlp.experts.{expert}.{projection}.weight"

hand = [
    (2, [(0, 0, "up_proj", 10), (0, 1, "up_proj", 11)]),
    (3, [(1, 2, "gate_proj", 12), (1, 0, "gate_proj", 10),
         (1, 1, "gate_proj", 11)]),
    (2, [(0, 0, "up_proj", 1), (0, 0, "up_proj", 2)]),
    (4, [(0, 3, "down_proj", 3), (0, 2, "down_proj", 2)]),
    (1, [(2, 0, "gate_proj", 7), (2, 0, "up_proj", 8),
         (2, 0, "down_proj", 9)]),
    (2, [(0, 0, "weird_proj", 1)]),
    (2, [(0, 2, "up_proj", 1), (0, 0, "up_proj", 2)]),
    (2, [(0, "not-an-id", "up_proj", 1)]),
    (2, [(0, -1, "up_proj", 1), (0, 0, "up_proj", 2)]),
]
cases = [(f"hand-{i}", count, events) for i, (count, events) in enumerate(hand)]
projections = ["gate_proj", "up_proj", "down_proj"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        expert_count = rng.choice([1, 2, 3, 4, 8])
        block = rng.randrange(0, 8)
        events = []
        shape = rng.randrange(6)
        selected = rng.sample(projections, rng.randrange(1, 4))
        if shape in (0, 1):
            ids = list(range(expert_count))
            for projection in selected:
                for expert in ids:
                    events.append((block, expert, projection, seed * 10000 + trial * 100
                                   + projections.index(projection) * 10 + expert))
        elif shape == 2 and expert_count > 1:
            events = [(block, 0, selected[0], 1), (block, 0, selected[0], 2)]
        elif shape == 3:
            events = [(block, rng.randrange(expert_count), rng.choice(projections),
                       rng.randrange(100000)) for _ in range(rng.randrange(0, expert_count * 4 + 1))]
        elif shape == 4:
            for projection in selected:
                events.append((block, 0, projection, 1))
                if expert_count > 1:
                    events.append((block, 0, projection, 2))
        else:
            events = [(block, expert, rng.choice(projections), rng.randrange(100000))
                      for expert in range(expert_count)]
        rng.shuffle(events)
        cases.append((f"seed-{seed}-{trial}", expert_count, events))

results = []
for name, expert_count, events in cases:
    model = scope["ReferenceBeamModel"]()
    model.hparams = {"num_attention_heads": 4, "head_dim": 8,
                     "num_experts": expert_count, "hidden_size": 32}
    model._n_dense_lead = 0
    model._experts = {}
    model.block_count = 8
    outputs = []
    expected_error = None
    try:
        for block, expert, projection, value in events:
            generated = source_method(
                model, Tensor(value), expert_name(block, expert, projection), block)
            for merged_name, data in generated or ():
                outputs.append({"name": merged_name, "data": data})
    except Exception as error:
        expected_error = str(error)
    results.append({"name": name, "expert_count": expert_count,
                    "events": [{"block_id": block, "expert_id": expert,
                                "projection": projection, "value": value}
                               for block, expert, projection, value in events],
                    "expected_outputs": outputs, "expected_error": expected_error})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Beam expert stream cases from b13726 source")
