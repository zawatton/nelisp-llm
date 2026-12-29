#!/usr/bin/env python3
"""Generate tokenizer merge cases by executing b13726 SpecialVocab."""
import ast
import json
import random
import sys
import tempfile
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/gguf-py/gguf/vocab.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpecialVocab")
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_try_load_from_tokenizer_json")
method.decorator_list = []
method.returns = None
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
class Logger:
    def warning(self, *_args, **_kwargs):
        pass
namespace = {"json": json, "logger": Logger()}
probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def run(merges, load_merges):
    probe = Probe()
    probe.merges = []
    probe.load_merges = load_merges
    probe.add_special_token = {}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "tokenizer.json").write_text(json.dumps({"model": {"merges": merges}}), encoding="utf-8")
        try:
            result = probe._try_load_from_tokenizer_json(path)
            return {"ok": True, "result": result, "merges": probe.merges}
        except Exception as error:
            return {"ok": False, "error": str(error), "merges": probe.merges}

hand = [None, [], ["a b", "c d"], [["a", "b"], ["c d", "e"]],
        [["a", "b", "c"]], [1, 2], ["a b", 3], "a b", {},
        [["", "x"], ["x y", "z"]]]
cases = [("hand", value, enabled) for value in hand for enabled in (False, True)]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        shape = rng.randrange(6)
        if shape == 0:
            merges = ["a b", "c d"]
        elif shape == 1:
            merges = [[rng.choice(["a", "a b", "", "xy"]), rng.choice(["b", "c d", ""])]
                      for _ in range(rng.randrange(1, 5))]
        elif shape == 2:
            merges = [["a"], ["b", "c"]]
        elif shape == 3:
            merges = [rng.choice([None, 3, {}, True])]
        elif shape == 4:
            merges = []
        else:
            merges = None
        cases.append((f"seed-{seed}", merges, rng.choice([False, True])))
output = [{"source": source, "merges_input": value, "load_merges": enabled,
           "expected": run(value, enabled)} for source, value, enabled in cases]
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
