#!/usr/bin/env python3
"""Compare EvalState.get_case with the reference method using fake datasets."""

import argparse
import ast
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/examples/llama-eval/llama-eval.py")
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537, 31415927, 20260713)


def reference_method():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "get_case")
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"),
         namespace)

    class Dataset:
        def __init__(self, record):
            self.record = record

        def get_question(self, index):
            return (index, self.record)

        def get_question_text(self, question):
            return question[1][0]

        def get_prompt(self, question):
            return question[1][1]

        def get_answer(self, question):
            return question[1][2]

    class State:
        get_case = namespace["get_case"]

        def __init__(self, record):
            self.dataset = Dataset(record)

    return State


def make_cases(seed, count):
    rng = random.Random(seed ^ 0xDADA)
    values = ("", "plain", "two\nlines", "  \t spaced ", "λ and café",
              "x" * 100, "quotes ' \" & <tag>", "emoji 🎵", "N/A", "-17")
    return [(rng.choice((0, 1, 7, -1, 2**31 - 1)),
             tuple(rng.choice(values) + (f"-{i}" if rng.randrange(2) else "")
                   for _ in range(3))) for i in range(count)]


def reference_rows(cases):
    State = reference_method()
    return ["G|" + "".join(f"{ord(char):06x}"
                           for char in "\n".join(State(record).get_case(index)))
            for index, record in cases]


def lisp_rows(runner, cases):
    encoded = "(" + " ".join(
        f"({index} {json.dumps(record[0], ensure_ascii=False)} "
        f"{json.dumps(record[1], ensure_ascii=False)} "
        f"{json.dumps(record[2], ensure_ascii=False)})"
        for index, record in cases) + ")"
    form = r'''(dolist (case 'CASES)
  (let* ((question (list :text (nth 1 case) :prompt (nth 2 case) :answer (nth 3 case)))
         (dataset (list :get-question (lambda (_index) question)
                        :get-question-text (lambda (value) (plist-get value :text))
                        :get-prompt (lambda (value) (plist-get value :prompt))
                        :get-answer (lambda (value) (plist-get value :answer))))
         (state (nl-llm-cli-eval-state-new "fixture" nil nil dataset))
         (result (nl-llm-cli-eval-state-get-case state (car case))))
    (princ (concat "G|" (mapconcat (lambda (char) (format "%06x" char))
                                     (string-to-list (mapconcat #'identity result "\n")) "") "\n"))))
'''.replace("CASES", encoded)
    script = (";; -*- lexical-binding: t; -*-\n(load-file "
              + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" + form)
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(script)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"), "-l", file.name])
        result = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                                capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return [line for line in result.stdout.splitlines() if line.startswith("G|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        cases = make_cases(seed, args.cases)
        expected, actual = reference_rows(cases), lisp_rows(args.runner, cases)
        failures = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(cases)
        mismatches += len(failures)
        print(f"eval_case_cases={len(cases)} seed={seed} mismatches={len(failures)}")
        for i, expected_row, actual_row in failures[:3]:
            print(f"  case={i} expected={expected_row!r} actual={actual_row!r}")
    print(f"eval_case_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
