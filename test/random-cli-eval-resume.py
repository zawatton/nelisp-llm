#!/usr/bin/env python3
"""Compare llama-eval completion and pending-task selection on varied states."""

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


def reference_methods():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in {"is_complete", "get_pending_tasks"}]
    for method in methods:
        method.returns = None
        for arg in method.args.args:
            arg.annotation = None
    namespace = {}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"), namespace)

    class State:
        def __init__(self, tasks, cases):
            self.all_tasks = tasks
            self.task_states = {"cases": cases}

    for method in methods:
        setattr(State, method.name, namespace[method.name])
    return State


def make_cases(seed, count):
    rng = random.Random(seed ^ 0xC0FFEE)
    statuses = (None, "ok", "pending", "server_error", "cancelled", "")
    output = []
    for case_idx in range(count):
        count_tasks = rng.choice((0, 1, 2, 3, 5, 9, 20))
        ids = [f"task-{rng.randrange(max(1, count_tasks // 2 + 1))}"
               for _ in range(count_tasks)]
        tasks = [(rng.randrange(50), task_id) for task_id in ids]
        case_rows = {}
        for task_id in set(ids):
            if rng.randrange(5):
                case_rows[task_id] = rng.choice(statuses)
        if rng.randrange(3) == 0:
            case_rows[f"extra-{case_idx}"] = rng.choice(statuses)
        output.append((tasks, case_rows))
    return output


def reference_rows(cases):
    State = reference_methods()
    result = []
    for tasks, rows in cases:
        state = State(tasks, {key: ({"status": value} if value is not None else {})
                              for key, value in rows.items()})
        pending = state.get_pending_tasks()
        result.append("C|" + ("1" if state.is_complete() else "0") + "|" +
                      ",".join(f"{i}:{task_id}" for i, task_id in pending))
    return result


def lisp_rows(runner, cases):
    encoded = "(" + " ".join(
        "(" + "(" + " ".join(f"({index} . {json.dumps(task_id, ensure_ascii=False)})"
                            for index, task_id in tasks) + ") (" +
        " ".join(f"({json.dumps(task_id, ensure_ascii=False)} "
                 f"{json.dumps(status, ensure_ascii=False) if status is not None else 'nil'})"
                 for task_id, status in rows.items()) + "))"
        for tasks, rows in cases) + ")"
    form = r'''(dolist (event 'CASES)
  (let ((state (nl-llm-cli-eval-state-new "fixture")))
    (setf (nl-llm-cli-eval-state-all-tasks state) (car event))
    (dolist (row (cadr event))
      (puthash (car row) (list :status (cadr row))
               (nl-llm-cli-eval-state-cases state)))
    (princ (format "C|%d|" (if (nl-llm-cli-eval-state-complete-p state) 1 0)))
    (princ (mapconcat (lambda (task) (format "%d:%s" (car task) (cdr task)))
                      (nl-llm-cli-eval-state-pending-tasks state) ","))
    (princ "\n")))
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
    return [line for line in result.stdout.splitlines() if line.startswith("C|")]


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
        print(f"eval_resume_cases={len(cases)} seed={seed} mismatches={len(failures)}")
        for i, expected_row, actual_row in failures[:3]:
            print(f"  case={i} expected={expected_row!r} actual={actual_row!r}")
    print(f"eval_resume_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
