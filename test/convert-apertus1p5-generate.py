#!/usr/bin/env python3
"""Execute b13726 Apertus1p5Model vocabulary-size validation."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/apertus.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == "Apertus1p5Model")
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

hand = [
    {"vocab_size": 10},
    {"vocab_size": 10, "output_vocab_size": None},
    {"vocab_size": 10, "output_vocab_size": 1},
    {"vocab_size": 10, "output_vocab_size": 10},
    {"vocab_size": 10, "output_vocab_size": 9},
    {"vocab_size": 10, "output_vocab_size": 0},
    {"vocab_size": 10, "output_vocab_size": -1},
    {"vocab_size": 10, "output_vocab_size": 11},
    {"vocab_size": 10, "output_vocab_size": True},
    {"vocab_size": 10, "output_vocab_size": False},
    {"vocab_size": 10, "output_vocab_size": 4.0},
    {"vocab_size": 10, "output_vocab_size": "4"},
    {"vocab_size": 0},
]
cases = [(f"hand-{i}", cfg) for i, cfg in enumerate(hand)]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        n_vocab = rng.choice([1, 2, 3, 16, 128, 32000, 65536])
        shape = rng.randrange(7)
        cfg = {"vocab_size": n_vocab}
        if shape == 0:
            pass
        elif shape == 1:
            cfg["output_vocab_size"] = rng.choice([None, n_vocab, 1])
        elif shape == 2:
            cfg["output_vocab_size"] = rng.choice([0, -1, n_vocab + 1, n_vocab * 2])
        elif shape == 3:
            cfg["output_vocab_size"] = rng.choice([True, False])
        elif shape == 4:
            cfg["output_vocab_size"] = rng.choice([0.5, 1.0, float(n_vocab)])
        elif shape == 5:
            cfg["output_vocab_size"] = rng.choice(["", "3", "vocab", "None"])
        else:
            cfg["output_vocab_size"] = rng.randrange(1, n_vocab + 1)
        cases.append((f"seed-{seed}-{trial}", cfg))

results = []
class Writer:
    def __getattr__(self, name):
        return lambda *args: calls.append([name, *args])

for name, hparams in cases:
    calls = []
    model = type("Model", (), {})()
    model.hparams = hparams
    model.gguf_writer = Writer()
    try:
        source_method(model)
        expected = {"operations": calls}
    except ValueError as error:
        expected = {"error": str(error)}
    results.append({"name": name, "hparams": hparams, "expected": expected})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Apertus 1.5 vocab-size cases from b13726 source")
