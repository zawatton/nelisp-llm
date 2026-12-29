#!/usr/bin/env python3
"""Execute the b13726 AfmoeModel metadata override for varied hparams."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/afmoe.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AfmoeModel")
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
              and n.name == "set_gguf_parameters")
# The inherited Llama metadata is tested separately. Keep and execute the
# exact six-field subclass body after removing its first super() call.
method.body = [n for n in method.body if not (
    isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
    and isinstance(n.value.func, ast.Attribute)
    and isinstance(n.value.func.value, ast.Call)
    and isinstance(n.value.func.value.func, ast.Name)
    and n.value.func.value.func.id == "super")]
method.decorator_list = []
module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
source_method = scope["set_gguf_parameters"]

keys = ["num_shared_experts", "moe_intermediate_size", "num_dense_layers",
        "route_norm", "route_scale", "sliding_window"]
hand = [
    {},
    {"num_shared_experts": 0},
    {"num_shared_experts": 1},
    {"num_shared_experts": None},
    {"moe_intermediate_size": 4096},
    {"num_dense_layers": 0},
    {"route_norm": False},
    {"route_norm": True},
    {"route_scale": 0.0},
    {"route_scale": 1.25},
    {"sliding_window": 2048},
    {"sliding_window": None},
    dict(zip(keys, [8, 14336, 2, True, 0.5, 4096])),
    {"unknown": 9, "num_experts": 64},
]
cases = [("hand-%d" % i, obj) for i, obj in enumerate(hand)]
values = {
    "num_shared_experts": [0, 1, 2, 8, None],
    "moe_intermediate_size": [0, 512, 2048, 8192, None],
    "num_dense_layers": [0, 1, 4, 12, None],
    "route_norm": [False, True, 0, 1, None],
    "route_scale": [-1.0, 0.0, 0.5, 1.0, None],
    "sliding_window": [0, 128, 2048, 8192, None],
}
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        cfg = {}
        for key in rng.sample(keys, rng.randrange(len(keys) + 1)):
            cfg[key] = rng.choice(values[key])
        if rng.random() < 0.35:
            cfg["extra_config"] = {"route_norm": "ignored"}
        cases.append((f"seed-{seed}-{trial}", cfg))

results = []
class Writer:
    def __getattr__(self, name):
        return lambda *args: calls.append([name, *args])

for name, hparams in cases:
    calls = []
    obj = type("Model", (), {})()
    obj.hparams = hparams
    obj.gguf_writer = Writer()
    source_method(obj)
    results.append({"name": name, "hparams": hparams, "operations": calls})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Afmoe metadata cases from b13726 source")
