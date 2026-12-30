#!/usr/bin/env python3
"""Compare eval result state updates to methods extracted from llama-eval.py."""

import argparse
import ast
import contextlib
import io
import json
import random
import subprocess
import tempfile
import threading
from math import sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/examples/llama-eval/llama-eval.py")
SEEDS = (104729, 104743, 8675309, 3, 29, 101, 2027, 65537, 31415927, 20260713)


def reference_functions():
    """Compile the exact state and interval methods from the reference source."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = {node.name: node for node in cls.body
               if isinstance(node, ast.FunctionDef)}
    functions = [methods[name] for name in
                 ("add_result", "n_server_errors", "accuracy_ci",
                  "print_server_errors", "print_existing_summary")]
    wilson = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef)
                  and node.name == "wilson_interval")
    functions.append(wilson)
    for function in functions:
        function.returns = None
        for arg in (*function.args.args, *function.args.kwonlyargs):
            arg.annotation = None
    namespace = {"threading": threading, "SERVER_ERROR": "server_error",
                 "sqrt": sqrt}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"),
         namespace)

    class State:
        def __init__(self):
            self.task_states = {}
            self.correct = 0
            self._lock = threading.Lock()

    for name in ("add_result", "n_server_errors", "accuracy_ci",
                 "print_server_errors", "print_existing_summary"):
        setattr(State, name, namespace[name])
    return State, namespace["wilson_interval"]


def make_events(seed, count):
    rng = random.Random(seed)
    events = []
    for index in range(count):
        task_id = (f"task-{rng.randrange(max(1, count // 4))}"
                   if rng.randrange(3) else f"unique-{seed}-{index}")
        events.append((
            task_id, f"prompt {index}", f"gold {rng.randrange(8)}",
            rng.choice((None, "response", "")), rng.choice((None, "answer", "")),
            {"reason": rng.choice(("", "parse error", "wrong answer"))},
            bool(rng.randrange(2)),
            rng.choice(("ok", "server_error", "pending", "cancelled")),
            rng.choice((None, 0, 1, 2, 128)),
            rng.choice((None, 0.0, 0.5, 1.0, 12.25)),
            rng.choice((None, 0.0, 1.0, 10.0, 250.5)),
            rng.choice((None, "reasoning", "")),
            rng.choice((None, "server-a", "server-b")),
            rng.randrange(4), rng.randrange(64)))
    return events


def elisp(value):
    if value is None:
        return "nil"
    if isinstance(value, bool):
        return "t" if value else "nil"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, dict):
        return "(" + " ".join(f"(:{key} {elisp(item)})"
                              for key, item in value.items()) + ")"
    return repr(value)


def reference_rows(events):
    State, _ = reference_functions()
    state = State()
    expected = []
    for event in events:
        state.add_result(*event)
        interval = state.accuracy_ci()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state.print_existing_summary()
        expected.append("|".join((str(state.correct),
                                  str(state.n_server_errors()),
                                  format(interval[0], ".17g"),
                                  format(interval[1], ".17g"),
                                  output.getvalue().rstrip("\n").replace("\n", "<NL>"))))
    return expected


def lisp_rows(runner, events):
    rows = "(" + " ".join("(" + " ".join(map(elisp, row)) + ")"
                          for row in events) + ")"
    form = r'''(let ((state (nl-llm-cli-eval-state-new "test"))
      (events 'EVENTS))
  (dolist (event events)
    (apply #'nl-llm-cli-eval-state-add-result (cons state event))
    (let ((interval (nl-llm-cli-eval-state-accuracy-ci state)))
      (princ (format "%d|%d|%.17g|%.17g"
                     (nl-llm-cli-eval-state-correct state)
                     (nl-llm-cli-eval-state-n-server-errors state)
                     (car interval) (cadr interval)))
      (princ (concat "|"
                     (replace-regexp-in-string
                      "\n" "<NL>"
                      (string-trim-right
                       (nl-llm-cli-eval-state-summary state) "\n"))
                     "\n")))))
'''.replace("EVENTS", rows)
    script = (";; -*- lexical-binding: t; -*-\n(load-file "
              + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" + form)
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(script)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"),
                         "-l", file.name])
        result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return [line for line in result.stdout.splitlines() if "|" in line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        events = make_events(seed, args.cases)
        expected = reference_rows(events)
        actual = lisp_rows(args.runner, events)
        failures = [(i, x, y) for i, (x, y) in
                    enumerate(zip(expected, actual)) if x != y]
        if len(expected) != len(actual):
            failures.append((-1, len(expected), len(actual)))
        total += len(events)
        mismatches += len(failures)
        print(f"eval_state_cases={len(events)} seed={seed} mismatches={len(failures)}")
        for failure in failures[:3]:
            print(f"  case={failure[0]} expected={failure[1]} actual={failure[2]}")
    print(f"eval_state_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
