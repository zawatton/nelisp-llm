#!/usr/bin/env python3
"""Execute the b13726 ArcticModel GGUF parameter override."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/arctic.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ArcticModel")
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
    {"vocab_size": 1, "hidden_size": 1, "num_attention_heads": 1},
    {"vocab_size": 32000, "hidden_size": 4096, "num_attention_heads": 32},
    {"vocab_size": 32000, "hidden_size": 4096, "num_attention_heads": 16},
    {"vocab_size": 65536, "hidden_size": 7169, "num_attention_heads": 28},
    {"vocab_size": 0, "hidden_size": 0, "num_attention_heads": 3},
]
cases = [(f"hand-{i}", cfg) for i, cfg in enumerate(hand)]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        heads = rng.choice([1, 2, 3, 4, 7, 8, 16, 24, 32, 64, 128])
        hidden = rng.choice([0, 1, heads - 1, heads, heads + 1,
                             heads * rng.randrange(1, 512),
                             heads * rng.randrange(1, 512) + rng.randrange(heads)])
        cfg = {"vocab_size": rng.choice([0, 1, 256, 32000, 65536, 131072]),
               "hidden_size": hidden, "num_attention_heads": heads}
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
    source_method(model)
    results.append({"name": name, "hparams": hparams, "operations": calls})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Arctic parameter cases from b13726 source")
