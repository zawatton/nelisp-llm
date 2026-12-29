#!/usr/bin/env python3
"""Execute b13726 Apertus1p5Model.set_vocab special-token extraction."""
import ast
import json
import random
import sys
import tempfile
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/apertus.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == "Apertus1p5Model")
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
              and n.name == "set_vocab")
method.body = [n for n in method.body if not (
    isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
    and isinstance(n.value.func, ast.Attribute)
    and isinstance(n.value.func.value, ast.Call)
    and isinstance(n.value.func.value.func, ast.Name)
    and n.value.func.value.func.id == "super")]
method.decorator_list = []
scope = {"json": json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)
source_method = scope["set_vocab"]

eot, eom = "<|assistant_end|>", "<|tools_suffix|>"
hand = [
    [{"content": eot, "id": 1}, {"content": eom, "id": 2}],
    [{"content": eom, "id": 2}, {"content": eot, "id": 1}],
    [{"content": eot, "id": 0}, {"content": eom, "id": 0}],
    [{"content": eot, "id": -1}, {"content": eom, "id": 42}],
    [{"content": eot, "id": "10"}, {"content": eom, "id": "11"}],
    [{"content": "other", "id": 0}],
    [{"content": eot, "id": 3}],
    [{"content": eom, "id": 5}],
    [{"content": eot, "id": 1}, {"content": eot, "id": 7},
     {"content": eom, "id": 2}],
    [{"content": eot, "id": 1}, {"content": eom, "id": 2},
     {"content": eom, "id": 8}],
]
cases = [(f"hand-{i}", items) for i, items in enumerate(hand)]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        items = []
        shape = rng.randrange(5)
        if shape != 0:
            items.append({"content": eot, "id": rng.choice([0, 1, 5, 42, -1, True, "7"])})
        if shape != 1:
            items.append({"content": eom, "id": rng.choice([0, 2, 6, 43, -2, False, "8"])})
        for _ in range(rng.randrange(0, 5)):
            items.append({"content": rng.choice([eot, eom, "<|other|>", "x"]),
                          "id": rng.choice([0, 3, 9, -1, True, "11"])})
        rng.shuffle(items)
        cases.append((f"seed-{seed}-{trial}", items))

results = []
class Writer:
    def __getattr__(self, name):
        return lambda *args: calls.append([name, *args])

with tempfile.TemporaryDirectory(prefix="apertus15-") as temp:
    directory = Path(temp)
    for name, items in cases:
        (directory / "tokenizer.json").write_text(
            json.dumps({"added_tokens": items}), encoding="utf-8")
        calls = []
        model = type("Model", (), {})()
        model.dir_model = directory
        model.gguf_writer = Writer()
        try:
            source_method(model)
            expected = {"operations": calls}
        except KeyError as error:
            expected = {"error": error.args[0], "operations": calls}
        results.append({"name": name, "added_tokens": items, "expected": expected})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Apertus 1.5 special-token cases from b13726 source")
