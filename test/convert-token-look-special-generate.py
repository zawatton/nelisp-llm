#!/usr/bin/env python3
"""Generate token shape cases from b13726 ModelBase.does_token_look_special."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "does_token_look_special")
method.decorator_list = []
method.returns = None
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[method], decorator_list=[])
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)

hand = ["", "<pad>", "<PAD>", "<mask>", "<2mass>", "[@BOS@]", "<|x|>", "<|>",
        "<|x", "x|>", "<｜x｜>", "<unused>", "<unused0>", "<unused_42>", "<unused42",
        "<unused42>>", " ordinary ", "<s>", "<|im_start|>", "<|assistant|>",
        "<｜tool｜>", "<|é|>", "<unusedé>", "<pad> ", " <pad>", "<<unused>>"]
cases = [("hand", token, kind) for token in hand for kind in ("str", "bytes", "bytearray", "memoryview")]
atoms = ["a", "PAD", "unused", "x", "|", "｜", "é", "2mass", "BOS"]
wrappers = [lambda s: s, lambda s: "<" + s + ">", lambda s: "<|" + s + "|>",
            lambda s: "<｜" + s + "｜>", lambda s: "<unused" + s + ">",
            lambda s: "x" + s, lambda s: s + "x"]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        shape = rng.choice(wrappers)
        token = shape("".join(rng.choice(atoms) for _ in range(rng.randrange(0, 4))))
        cases.append((f"seed-{seed}", token, rng.choice(["str", "bytes", "bytearray", "memoryview"])))
out = []
for source, token, kind in cases:
    obj = namespace["Probe"]()
    expected = obj.does_token_look_special(token.encode("utf-8")) if kind != "str" else obj.does_token_look_special(token)
    out.append({"source": source, "text": token, "kind": kind,
                "bytes": list(token.encode("utf-8")), "expected": expected})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
