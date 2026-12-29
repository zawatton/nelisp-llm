#!/usr/bin/env python3
"""Execute b13726 BeamModel.set_gguf_parameters for varied configurations."""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/beam.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BeamModel")
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
              and n.name == "set_gguf_parameters")
method.body = [n for n in method.body if not (
    isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
    and isinstance(n.value.func, ast.Attribute)
    and isinstance(n.value.func.value, ast.Call)
    and isinstance(n.value.func.value.func, ast.Name)
    and n.value.func.value.func.id == "super")]
method.decorator_list = []
scope = {"gguf": SimpleNamespace(
    ExpertGatingFuncType=SimpleNamespace(SIGMOID=2))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)
source_method = scope["set_gguf_parameters"]

hand = [
    ({"head_dim": 1, "sliding_window": 1, "layer_types": [],
      "moe_intermediate_size": 1, "routed_scaling_factor": 1.0}, 0),
    ({"head_dim": 64, "sliding_window": 4096,
      "layer_types": ["sliding_attention", "full_attention"],
      "moe_intermediate_size": 14336, "routed_scaling_factor": 1.25}, 1),
    ({"head_dim": 128, "sliding_window": 8192,
      "layer_types": ["full_attention", "sliding_attention", "sliding_attention"],
      "moe_intermediate_size": 32768, "norm_topk_prob": False,
      "routed_scaling_factor": 0.5, "final_logit_softcapping": 30.0}, 2),
    ({"head_dim": 32, "sliding_window": 0,
      "layer_types": ["sliding_attention"], "moe_intermediate_size": 0,
      "norm_topk_prob": 0, "routed_scaling_factor": -1.0,
      "final_logit_softcapping": None}, 0),
]
cases = [(f"hand-{i}", cfg, dense) for i, (cfg, dense) in enumerate(hand)]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        layer_count = rng.randrange(0, 17)
        cfg = {
            "head_dim": rng.choice([16, 32, 64, 80, 96, 128, 160]),
            "sliding_window": rng.choice([0, 128, 256, 1024, 4096, 8192]),
            "layer_types": [rng.choice(["full_attention", "sliding_attention"])
                            for _ in range(layer_count)],
            "moe_intermediate_size": rng.choice([0, 512, 2048, 8192, 14336, 32768]),
            "routed_scaling_factor": rng.choice([-1.0, 0.0, 0.25, 0.5, 1.0, 1.75, 2]),
        }
        if rng.random() < 0.7:
            cfg["norm_topk_prob"] = rng.choice([None, True, False, 0, 1, "", "false", [], [0]])
        if rng.random() < 0.55:
            cfg["final_logit_softcapping"] = rng.choice([None, 0, 10, 20.5, 30.0, 100])
        dense = rng.randrange(layer_count + 1)
        cases.append((f"seed-{seed}-{trial}", cfg, dense))

results = []
class Writer:
    def __getattr__(self, name):
        return lambda *args: calls.append([name, *args])

for name, hparams, dense_count in cases:
    calls = []
    model = type("Model", (), {})()
    model.hparams = hparams
    model._n_dense_lead = dense_count
    model.NOPE_SCALE_POWER = 0.1
    model.NOPE_SCALE_LENGTH = 2048
    model.gguf_writer = Writer()
    source_method(model)
    results.append({"name": name, "hparams": hparams,
                    "dense_leading_count": dense_count, "operations": calls})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Beam parameter cases from b13726 source")
