#!/usr/bin/env python3
"""Compare HTML escaping against the b13726 EvalState method."""

import argparse
import ast
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/examples/llama-eval/llama-eval.py")
SEEDS = (552743, 655817, 823123, 991073, 1234567, 2345671, 3456787,
         4567891, 5678903, 6789019)


def reference_function():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_escape_html")
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_escape_html"]


def make_values(seed, count):
    rng = random.Random(seed ^ 0xE5CA9E)
    atoms = ("", "&", "<", ">", '"', "'", "&amp;", "<script>",
             "quote ' and \"", "λ café 🎵", "中文", "\n\r\t", "\x00", "x" * 300)
    alphabet = "&<>\"'abcXYZ09 λ🎵/;"
    values = list(atoms)
    for _ in range(max(0, count - len(values))):
        shape = rng.randrange(5)
        if shape == 0:
            values.append("".join(rng.choice(alphabet) for _ in range(rng.randrange(80))))
        elif shape == 1:
            values.append(rng.choice(atoms) * rng.randrange(8))
        elif shape == 2:
            values.append("<" + "&".join(rng.choice(atoms) for _ in range(rng.randrange(1, 8))) + ">")
        elif shape == 3:
            values.append("".join(chr(rng.randrange(0x20, 0x400)) for _ in range(rng.randrange(50))))
        else:
            values.append(rng.choice(atoms))
    return values


def lisp_values(runner, values):
    encoded = "(" + " ".join(json.dumps(value, ensure_ascii=False) for value in values) + ")"
    form = r'''(dolist (value 'VALUES)
  (let ((output (nl-llm-cli-eval-escape-html value)))
    (princ (concat "A|" (mapconcat (lambda (char) (format "%06x" char))
                                    (string-to-list output) "") "\n"))))'''.replace("VALUES", encoded)
    script = ("(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" + form)
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(script)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"), "-l", file.name])
        result = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                                capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return ["".join(chr(int(line[i:i + 6], 16)) for i in range(2, len(line), 6))
            for line in result.stdout.splitlines() if line.startswith("A|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    escape = reference_function()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        values = make_values(seed, args.cases)
        expected = [escape(None, value) for value in values]
        actual = lisp_values(args.runner, values)
        failures = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(values)
        mismatches += len(failures)
        print(f"eval_escape_html_cases={len(values)} seed={seed} mismatches={len(failures)}")
        for i, want, got in failures[:3]:
            print(f"  case={i} expected={want!r} actual={got!r}")
    print(f"eval_escape_html_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
