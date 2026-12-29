#!/usr/bin/env python3
"""Generate merges.txt parser cases by executing b13726 source."""
import ast
import random
import sys
import tempfile
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/gguf-py/gguf/vocab.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpecialVocab")
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_try_load_merges_txt")
method.decorator_list = []
method.returns = None
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
class Logger:
    def warning(self, *_args, **_kwargs):
        pass
namespace = {"logger": Logger()}
probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def run(contents):
    probe = Probe()
    probe.merges = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        if contents is not None:
            (path / "merges.txt").write_text(contents, encoding="utf-8")
        found = probe._try_load_merges_txt(path)
    return found, probe.merges

hand = [None, "", "#version: 0.2\na b\nc d\n", "a b\nc d\n",
        "\n#not-header a b\n", "#header\n\n a   b \nthree words here\nleft right tail\n",
        "a\tb\nleft\u2003right\n", "# header\nfoo bar\nfoo bar\n", "one\n\n two three\n"]
cases = [("hand", text) for text in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        lines = []
        if rng.random() < .4:
            lines.append(rng.choice(["#version: 0.2", "#", "#comment", ""]))
        for _ in range(rng.randrange(0, 9)):
            tokens = [rng.choice(["a", "bb", "piece 2", "", "x\ty", "z"])
                      for _ in range(rng.randrange(0, 5))]
            lines.append(rng.choice([" ", "\t", "  "]).join(tokens))
        cases.append((f"seed-{seed}", "\n".join(lines)))
output = []
for source, contents in cases:
    found, merges = run(contents)
    output.append({"source": source, "contents": contents,
                   "expected": {"found": found, "merges": merges}})
Path(sys.argv[1]).write_text(__import__("json").dumps(output, ensure_ascii=False), encoding="utf-8")
