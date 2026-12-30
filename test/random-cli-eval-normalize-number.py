#!/usr/bin/env python3
"""Compare normalize_number with llama-eval's Unicode digit prefix rule."""

import argparse
import ast
import json
import random
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/examples/llama-eval/llama-eval.py")
SEEDS = (552743, 655817, 823123, 991073, 1234567, 2345671, 3456787,
         4567891, 5678903, 6789019)


def reference_function():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "normalize_number")
    function.returns = None
    for arg in function.args.args:
        arg.annotation = None
    namespace = {"re": __import__("re")}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["normalize_number"]


def make_values(seed, count):
    rng = random.Random(seed ^ 0xDEC1A1)
    digits = [chr(codepoint) for codepoint in range(0x110000)
              if unicodedata.category(chr(codepoint)) == "Nd"]
    chunks = ("", "0", "00", "123tail", "-12", "+34", " 56", "\t78",
              "12.5", "١٢٣abc", "１２３x", "²3", "Ⅷ2", "\u0669\u0663!",
              "x123", "\n5", "9\u0301", "7_8", "999999999999999999")
    values = list(chunks) + ["1" * 4300, "1" * 4301, "9" * 5000]
    alphabet = "abcXYZ+-. _\t\n\u0665\u06f7\u0968\uff18\U0001d7d0"
    for _ in range(max(0, count - len(values))):
        shape = rng.randrange(7)
        if shape == 0:
            values.append("".join(rng.choice(digits) for _ in range(rng.randrange(1, 20)))
                          + rng.choice(("", "x", ".5", "_2", " end")))
        elif shape == 1:
            values.append(rng.choice(digits) + "".join(rng.choice(alphabet) for _ in range(rng.randrange(30))))
        elif shape == 2:
            values.append(rng.choice("abc +-.\t") + "".join(rng.choice(digits) for _ in range(rng.randrange(1, 12))))
        elif shape == 3:
            values.append("".join(rng.choice(alphabet) for _ in range(rng.randrange(40))))
        elif shape == 4:
            values.append("".join(rng.choice(digits) for _ in range(rng.randrange(1, 80))))
        elif shape == 5:
            values.append(rng.choice(chunks))
        else:
            values.append("".join(chr(rng.randrange(0x20, 0x3000))
                                   for _ in range(rng.randrange(40))))
    return values


def lisp_values(runner, values):
    encoded = "(" + " ".join(json.dumps(value, ensure_ascii=False) for value in values) + ")"
    form = r'''(let ((json-null :null))
  (dolist (value 'VALUES)
    (let ((result
           (condition-case err
               (vector "ok" (let ((number (nl-llm-cli-eval-normalize-number value)))
                              (if (null number) :null number)))
             (error (vector "error" (error-message-string err))))))
      (princ (concat "D|" (json-encode result) "\n")))))'''.replace("VALUES", encoded)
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
    return [json.loads(line[2:]) for line in result.stdout.splitlines() if line.startswith("D|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    normalize = reference_function()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        values = make_values(seed, args.cases)
        expected = []
        for value in values:
            try:
                expected.append(["ok", normalize(value)])
            except Exception as error:
                expected.append(["error", str(error)])
        actual = lisp_values(args.runner, values)
        failures = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(values)
        mismatches += len(failures)
        print(f"eval_normalize_number_cases={len(values)} seed={seed} mismatches={len(failures)}")
        for i, want, got in failures[:3]:
            print(f"  case={i} expected={want!r} actual={got!r}")
    print(f"eval_normalize_number_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
