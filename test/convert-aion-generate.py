#!/usr/bin/env python3
"""Execute b13726 Aion metadata override for generated layer configurations."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/aion.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AionModel")
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
              and n.name == "set_gguf_parameters")
method.body = [n for n in method.body if not (
    isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
    and isinstance(n.value.func, ast.Attribute)
    and isinstance(n.value.func.value, ast.Call)
    and isinstance(n.value.func.value.func, ast.Name)
    and n.value.func.value.func.id == "super")]
method.decorator_list = []
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)
source_method = scope["set_gguf_parameters"]

vocab_method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
                    and n.name == "set_vocab")
vocab_method.decorator_list = []
vocab_scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[vocab_method], type_ignores=[])),
              str(SOURCE), "exec"), vocab_scope)
source_vocab_method = vocab_scope["set_vocab"]
vocab_calls = []
class VocabProbe:
    def _set_vocab_gpt2(self):
        vocab_calls.append(["set_vocab_gpt2"])
source_vocab_method(VocabProbe())
vocab_operations = vocab_calls

hand = [
    {"layer_types": [], "sliding_window": 0, "rope_parameters": {"sliding_attention": {}}},
    {"layer_types": ["full_attention"], "sliding_window": 128,
     "rope_parameters": {"sliding_attention": {"rope_type": "default"}}},
    {"layer_types": ["sliding_attention"], "sliding_window": 2048,
     "rope_parameters": {"sliding_attention": {}}},
    {"layer_types": ["full_attention", "sliding_attention", "full_attention"],
     "sliding_window": 512, "rope_parameters": {"sliding_attention": {"rope_type": "default"}}},
    {"layer_types": ["global"], "sliding_window": 256,
     "rope_parameters": {"sliding_attention": {}}},
    {"layer_types": ["full_attention"], "sliding_window": 256,
     "rope_parameters": {"sliding_attention": {"rope_type": "linear"}}},
    {"layer_types": ["full_attention", "bad"], "sliding_window": 256,
     "rope_parameters": {"sliding_attention": {"rope_type": "linear"}}},
]
cases = [(f"hand-{i}", cfg) for i, cfg in enumerate(hand)]
layer_values = ["full_attention", "sliding_attention", "global", "local", None]
rope_values = ["default", "linear", "yarn", "dynamic", None]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        layers = [rng.choice(layer_values) for _ in range(rng.randrange(0, 9))]
        if rng.random() < 0.25:
            layers = [rng.choice(["full_attention", "sliding_attention"])
                      for _ in range(rng.randrange(0, 12))]
        sliding = {}
        if rng.random() < 0.6:
            sliding["rope_type"] = rng.choice(rope_values)
        cfg = {
            "layer_types": layers,
            "sliding_window": rng.choice([0, 128, 256, 2048, 8192]),
            "rope_parameters": {"sliding_attention": sliding},
        }
        cases.append((f"seed-{seed}-{trial}", cfg))

results = []
class Writer:
    def __getattr__(self, name):
        return lambda *args: calls.append([name, *args])

for name, config in cases:
    calls = []
    model = type("Model", (), {})()
    model.hparams = {k: v for k, v in config.items() if k != "rope_parameters"}
    model.rope_parameters = config["rope_parameters"]
    model.gguf_writer = Writer()
    try:
        source_method(model)
        expected = {"operations": calls}
    except ValueError as error:
        expected = {"error": str(error)}
    results.append({"name": name, "config": config, "expected": expected,
                    "vocab_operations": vocab_operations})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Aion metadata cases from b13726 source")
