#!/usr/bin/env python3
"""Compare progress rows with the exact llama-eval methods from b13726."""

import argparse
import ast
import contextlib
import io
import json
import random
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/examples/llama-eval/llama-eval.py")
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537, 31415927, 20260713)
CODE = {"humaneval", "classeval", "agentic"}


def reference_functions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = {node.name: node for node in cls.body
               if isinstance(node, ast.FunctionDef)}
    functions = [methods[name] for name in ("_display_pair", "print_progress")]
    for method in functions:
        method.returns = None
        for arg in (*method.args.args, *method.args.kwonlyargs):
            arg.annotation = None
    namespace = {"CODE_SUITES": CODE, "SERVER_ERROR": "server_error", "json": json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"),
         namespace)

    class State:
        _display_pair = namespace["_display_pair"]
        print_progress = namespace["print_progress"]

        def __init__(self, dataset_type, processed):
            self.dataset_type = dataset_type
            self.processed = processed

    return State


def make_cases(seed, count):
    rng = random.Random(seed ^ 0xE7A1)
    datasets = ("hellaswag", "winogrande", "multiple_choice", "humaneval",
                "classeval", "agentic", "custom", "empty")
    words = ("", "  ", "question", "first line\nsecond line", "x" * 42,
             "y" * 43, "z" * 44, "unicode λ 🎵 text", "x|y", "tabs\tinside")
    cases = []
    for i in range(count):
        dataset = rng.choice(datasets)
        shape = rng.randrange(10)
        if shape == 0:
            expected = '{"task_id":"task-%d"}' % rng.randrange(9)
        elif shape == 1:
            expected = "{}"
        elif shape == 2:
            expected = "not json"
        else:
            expected = rng.choice(("gold", "", "expected\nmore", "x" * 60))
        grader = {"reason": rng.choice(("", "wrong", "syntax error", "r" * 40,
                                       "Unicode λ"))}
        answer = rng.choice((None, "", "answer", "bad\nanswer", "a" * 35))
        cases.append((dataset, rng.randrange(0, 500), rng.randrange(0, 20),
                      f"task-{i}-λ", expected, answer,
                      rng.choice(words), grader, bool(rng.randrange(2)),
                      rng.choice(("ok", "server_error", "pending")),
                      rng.choice((None, 0, 1, 12, 2048)),
                      rng.choice((None, 0.0, 0.04, 1.25, 12345.678)),
                      rng.choice((None, 0.0, 1.0, 10.0, 10001.0)),
                      rng.choice((None, "", "local", "server-λ"))))
    return cases


def reference_rows(cases):
    State = reference_functions()
    rows = []
    for dataset, processed, correct, task_id, expected, answer, question, grader, ok, status, tokens, tps, gen_ms, server in cases:
        state = State(dataset, processed)
        task = type("Task", (), {"task_id": task_id, "expected": expected,
                    "answer": answer, "question_text": question, "grader_log": grader,
                    "correct": ok, "status": status, "tokens": tokens,
                    "tps_gen": tps, "t_gen_ms": gen_ms, "server_name": server})()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state.print_progress(task, 1000, correct)
        rows.append(output.getvalue())
    return rows


def elisp(value):
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "t" if value else "nil"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        return "(" + " ".join(f":{key} {elisp(item)}" for key, item in value.items()) + ")"
    return repr(value)


def lisp_rows(runner, cases):
    rows = "(" + " ".join("(" + " ".join(map(elisp, row)) + ")" for row in cases) + ")"
    form = r'''(dolist (row 'ROWS)
  (let* ((state (nl-llm-cli-eval-state-new (nth 0 row)))
         (_ (setf (nl-llm-cli-eval-state-processed state) (nth 1 row)))
         (task (list :task_id (nth 3 row) :expected (nth 4 row) :answer (nth 5 row)
                     :question_text (nth 6 row) :grader_log (nth 7 row)
                     :correct (nth 8 row) :status (nth 9 row) :tokens (nth 10 row)
                     :tps_gen (nth 11 row) :t_gen_ms (nth 12 row) :server_name (nth 13 row)))
         (output (nl-llm-cli-eval-state-progress state task 1000 (nth 2 row))))
    (princ (concat "P|" (mapconcat (lambda (char) (format "%06x" char))
                                     (string-to-list output) "") "\n"))))
'''.replace("ROWS", rows)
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
        raise RuntimeError(result.stderr[-1200:])
    return ["".join(chr(int(line[i:i + 6], 16))
                    for i in range(2, len(line), 6))
            for line in result.stdout.splitlines() if line.startswith("P|")]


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
        failures = [(i, x, y) for i, (x, y) in enumerate(zip(expected, actual)) if x != y]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(cases)
        mismatches += len(failures)
        print(f"eval_progress_cases={len(cases)} seed={seed} mismatches={len(failures)}")
        for index, want, got in failures[:3]:
            print(f"  case={index} expected={want!r} actual={got!r}")
    print(f"eval_progress_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
