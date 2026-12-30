#!/usr/bin/env python3
"""Compare the task list report with the b13726 EvalState method."""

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


def reference_method():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    functions = [methods[name] for name in ("print_all_tasks", "get_case")]
    for function in functions:
        function.returns = None
        for arg in function.args.args:
            arg.annotation = None
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)

    class Dataset:
        def __init__(self, record):
            self.record = record

        def get_question(self, index):
            return index

        def get_question_text(self, question):
            return self.record[0]

        def get_prompt(self, question):
            return self.record[1]

        def get_answer(self, question):
            return self.record[2]

    class State:
        print_all_tasks = namespace["print_all_tasks"]
        get_case = namespace["get_case"]

        def __init__(self, dataset_type, record, tasks, cases):
            self.dataset_type = dataset_type
            self.dataset = Dataset(record)
            self.tasks = tasks
            self.all_tasks = tasks
            self.task_states = {"cases": cases}

    return State


def make_cases(seed, count):
    rng = random.Random(seed ^ 0xA11)
    values = ("", "plain", "question\nextra", "λ café 🎵", "x" * 44, "y" * 70,
              "quotes '<tag>'", "two words", "N/A")
    datasets = ("fixture", "humaneval", "winogrande")
    events = []
    for case_num in range(count):
        dataset = rng.choice(datasets)
        record = tuple(rng.choice(values) for _ in range(3))
        tasks = [(rng.randrange(12), f"task-{case_num}-{i}-λ")
                 for i in range(rng.randrange(0, 9))]
        rows = {}
        for _index, task_id in tasks:
            if rng.randrange(3):
                rows[task_id] = {
                    "status": rng.choice(("ok", "pending", "server_error", "cancelled")),
                    "answer": rng.choice((None, *values)),
                    "correct": bool(rng.randrange(2)),
                    "tokens": rng.choice((None, 0, 1, 100)),
                    "tps_gen": rng.choice((None, 0.0, 1.25, 99.9)),
                    "t_gen_ms": rng.choice((None, 0.0, 5.5, 1000.0)),
                    "server_name": rng.choice((None, "", "srv λ")),
                }
        events.append((dataset, record, tasks, rows))
    return events


def reference_rows(events):
    State = reference_method()
    result = []
    for dataset, record, tasks, rows in events:
        state = State(dataset, record, tasks, rows)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            state.print_all_tasks()
        result.append(output.getvalue())
    return result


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


def lisp_rows(runner, events):
    encoded = "(" + " ".join(
        "(" + " ".join((elisp(dataset), "(" + " ".join(map(elisp, record)) + ")",
                         "(" + " ".join(f"({index} . {elisp(task_id)})"
                                        for index, task_id in tasks) + ")",
                         "(" + " ".join(f"({elisp(task_id)} {elisp(row)})"
                                        for task_id, row in rows.items()) + ")")) + ")"
        for dataset, record, tasks, rows in events) + ")"
    form = r'''(dolist (event 'EVENTS)
  (let* ((dataset-type (nth 0 event))
         (record (nth 1 event))
         (dataset (list :get-question (lambda (index) index)
                        :get-question-text (lambda (_question) (nth 0 record))
                        :get-prompt (lambda (_question) (nth 1 record))
                        :get-answer (lambda (_question) (nth 2 record))))
         (state (nl-llm-cli-eval-state-new dataset-type nil nil dataset)))
    (setf (nl-llm-cli-eval-state-all-tasks state) (nth 2 event)
          (nl-llm-cli-eval-state-tasks state) (nth 2 event))
    (dolist (row (nth 3 event))
      (puthash (car row) (cadr row) (nl-llm-cli-eval-state-cases state)))
    (let ((output (nl-llm-cli-eval-state-all-tasks-report state)))
      (princ (concat "A|" (mapconcat (lambda (char) (format "%06x" char))
                                      (string-to-list output) "") "\n")))))
'''.replace("EVENTS", encoded)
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
    return ["".join(chr(int(line[i:i + 6], 16)) for i in range(2, len(line), 6))
            for line in result.stdout.splitlines() if line.startswith("A|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        events = make_cases(seed, args.cases)
        expected, actual = reference_rows(events), lisp_rows(args.runner, events)
        failures = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(events)
        mismatches += len(failures)
        print(f"eval_all_tasks_cases={len(events)} seed={seed} mismatches={len(failures)}")
        for i, want, got in failures[:3]:
            print(f"  case={i} expected={want!r} actual={got!r}")
    print(f"eval_all_tasks_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
