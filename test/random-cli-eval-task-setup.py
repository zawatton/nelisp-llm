#!/usr/bin/env python3
"""Compare eval task chunking and shuffled order to the reference method."""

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


def reference_setup():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "setup_tasks")
    method.returns = None
    for arg in (*method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    namespace = {"random": random}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"),
         namespace)

    class State:
        def __init__(self, dataset_type, size):
            self.dataset_type = dataset_type
            self.dataset = list(range(size))
            self.tasks = []
            self.all_tasks = []

    State.setup_tasks = namespace["setup_tasks"]
    return State


def make_cases(seed, count):
    rng = random.Random(seed ^ 0x51A7)
    cases = []
    sizes = (1, 2, 3, 7, 16, 31, 64, 127)
    seeds = (0, 1, 2, 42, 1234, 8675309, -17, 1 << 45)
    for _ in range(count):
        size = rng.choice(sizes)
        shape = rng.randrange(8)
        if shape == 0:
            n_cases = None
        elif shape == 1:
            n_cases = 0
        elif shape == 2:
            n_cases = rng.randrange(1, size + 1)
        elif shape == 3:
            n_cases = size
        elif shape == 4:
            n_cases = size + rng.randrange(1, size + 1)
        elif shape == 5:
            n_cases = 3 * size + rng.randrange(1, size + 1)
        elif shape == 6:
            n_cases = rng.randrange(0, 512)
        else:
            n_cases = rng.choice((size - 1, size + 1, 2 * size, 4 * size + 3))
        cases.append((size, n_cases, rng.choice(seeds)))
    return cases


def reference_rows(cases):
    State = reference_setup()
    results = []
    for size, n_cases, seed in cases:
        state = State("fixture", size)
        state.setup_tasks(n_cases=n_cases, seed=seed)
        results.append("T|" + ",".join(f"{index}:{task_id}"
                                      for index, task_id in state.tasks))
    return results


def lisp_rows(runner, cases):
    encoded = "(" + " ".join(
        f"({size} {'nil' if n_cases is None else n_cases} {seed})"
        for size, n_cases, seed in cases) + ")"
    form = r'''(let ((cases 'CASES))
  (dolist (case cases)
    (let* ((state (nl-llm-cli-eval-state-new "fixture"))
           (tasks (nl-llm-cli-eval-state-setup-tasks
                   state (nth 0 case) (nth 1 case) (nth 2 case))))
      (princ (concat "T|"
                     (mapconcat (lambda (row)
                                  (format "%d:%s" (car row) (cdr row)))
                                tasks ",") "\n")))))
'''.replace("CASES", encoded)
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
    return [line for line in result.stdout.splitlines() if line.startswith("T|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        cases = make_cases(seed, args.cases)
        expected = reference_rows(cases)
        actual = lisp_rows(args.runner, cases)
        failures = [(i, x, y) for i, (x, y) in
                    enumerate(zip(expected, actual)) if x != y]
        if len(expected) != len(actual):
            failures.append((-1, len(expected), len(actual)))
        total += len(cases)
        mismatches += len(failures)
        print(f"eval_task_setup_cases={len(cases)} seed={seed} mismatches={len(failures)}")
        for failure in failures[:3]:
            print(f"  case={failure[0]} expected={failure[1]} actual={failure[2]}")
    print(f"eval_task_setup_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
