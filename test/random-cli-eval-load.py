#!/usr/bin/env python3
"""Compare state-file loading with b13726 EvalState.load and source dump data."""

import argparse
import ast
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


def reference_state():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    functions = [methods[name] for name in ("dump", "get_case", "accuracy_ci", "load")]
    functions.append(next(node for node in tree.body
                          if isinstance(node, ast.FunctionDef) and node.name == "wilson_interval"))
    for function in functions:
        function.returns = None
        for arg in function.args.args:
            arg.annotation = None
    namespace = {"json": json, "threading": threading, "Path": Path,
                 "sqrt": sqrt, "SERVER_ERROR": "server_error"}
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
        dump = namespace["dump"]
        get_case = namespace["get_case"]
        accuracy_ci = namespace["accuracy_ci"]
        load = namespace["load"]

        def __init__(self, dataset_type, sampling_config=None, output_file=None, model_name=None):
            self.dataset_type = dataset_type
            self.sampling_config = sampling_config or {}
            self.output_file = output_file or Path("state.json")
            self.model_name = model_name
            self.tasks = []
            self.all_tasks = []
            self.task_states = {}
            self.total = 0
            self.correct = 0
            self.total_time = 0.0
            self._lock = threading.Lock()
            self.dataset = Dataset(("question", "prompt", "gold"))

        def load_dataset(self):
            self.dataset = Dataset(("question", "prompt", "gold"))

        def dump_html(self, tasks_to_save, all_cases):
            pass

    return State


def make_events(seed, count):
    rng = random.Random(seed ^ 0x10AD)
    words = ("", "plain", "two\nlines", "unicode λ 🎵", "<tag>&'\"", "x" * 70)
    statuses = ("ok", "pending", "server_error", "cancelled")
    events = []
    for _ in range(count):
        dataset = rng.choice(("fixture", "code_suite", "has_under_scores"))
        tasks = [(rng.randrange(8), f"{dataset}_{rng.randrange(3):03}_{i:03}")
                 for i in range(rng.randrange(0, 9))]
        if tasks and rng.randrange(4) == 0:
            tasks.append(tasks[-1])
        cases = {}
        for _idx, task_id in tasks:
            if rng.randrange(3):
                cases[task_id] = {
                    "task_id": task_id, "prompt": rng.choice(words),
                    "expected": rng.choice(words), "question_text": rng.choice(words),
                    "response": rng.choice((None, *words)), "answer": rng.choice((None, *words)),
                    "grader_log": {"reason": rng.choice(words)},
                    "correct": bool(rng.randrange(2)), "status": rng.choice(statuses),
                    "tokens": rng.choice((None, 0, 1, 100)),
                    "tps_gen": rng.choice((None, 0.0, 1.25, 88.8)),
                    "t_gen_ms": rng.choice((None, 0.0, 12.5, 1000.25)),
                    "reasoning_content": rng.choice((None, *words)),
                    "server_name": rng.choice((None, "", "srv-λ")),
                    "chunk_idx": rng.randrange(4), "problem_idx": rng.randrange(8),
                }
        events.append({
            "dataset": dataset, "model": rng.choice((None, "model-λ", "")),
            "sampling": {"temperature": rng.choice((None, 0.0, 0.4)),
                         "top_k": rng.choice((None, 0, 40))},
            "total": rng.choice((0, 0, rng.randrange(200))),
            "correct": rng.randrange(200), "time": rng.choice((0.0, 1.0, 5.75)),
            "tasks": tasks, "cases": cases,
            "record": tuple(rng.choice(words) for _ in range(3)),
        })
    return events


def reference_rows(events):
    State = reference_state()
    rows = []
    fixtures = []
    for event in events:
        state = State(event["dataset"], event["sampling"], None, event["model"])
        state.dataset = State("fixture").dataset.__class__(event["record"])
        state.tasks = event["tasks"]
        state.all_tasks = event["tasks"]
        state.task_states = {"cases": event["cases"]}
        state.total = event["total"]
        state.correct = event["correct"]
        state.total_time = event["time"]
        with tempfile.TemporaryDirectory() as directory:
            state.output_file = Path(directory) / "state.json"
            state.dump()
            content = state.output_file.read_text(encoding="utf-8")
            loaded = State.load(state.output_file)
            fixtures.append(content)
            rows.append({
                "id": loaded.dataset_type, "model_name": loaded.model_name,
                "sampling_config": loaded.sampling_config,
                "tasks": [[index, task_id] for index, task_id in loaded.tasks],
                "task_states": loaded.task_states,
                "total": loaded.total, "correct": loaded.correct,
                "total_time": loaded.total_time,
                "cases": loaded.task_states.get("cases", {}),
            })
    return fixtures, rows


def lisp_rows(runner, fixtures):
    encoded = "(" + " ".join(json.dumps(fixture, ensure_ascii=False) for fixture in fixtures) + ")"
    form = r'''(defun normalize-json (value)
  (cond
   ((hash-table-p value)
    (let ((result (make-hash-table :test 'equal)))
      (maphash (lambda (key item) (puthash key (normalize-json item) result)) value)
      result))
   ((and (consp value) (keywordp (car value)))
    (let ((result (make-hash-table :test 'equal)) (items value))
      (while items
        (let* ((key (pop items)) (item (pop items))
               (name (substring (symbol-name key) 1)))
          (puthash name (if (and (equal name "correct") (null item)) json-false
                          (normalize-json item)) result)))
      result))
   ((consp value) (vconcat (mapcar #'normalize-json value)))
   ((null value) json-null)
   ((eq value :false) json-false)
   (t value)))
(dolist (content 'FIXTURES)
  (let ((path (make-temp-file "nl-llm-eval-load-")))
    (unwind-protect
        (progn
          (with-temp-file path (insert content))
          (let* ((state (nl-llm-cli-eval-state-load path
                         (lambda (_dataset-type) nil)))
                 (snapshot (list
                            :id (nl-llm-cli-eval-state-dataset-type state)
                            :model_name (nl-llm-cli-eval-state-model-name state)
                            :sampling_config (nl-llm-cli-eval-state-sampling-config state)
                            :tasks (vconcat (mapcar (lambda (task)
                                                      (vector (car task) (cdr task)))
                                                    (nl-llm-cli-eval-state-tasks state)))
                            :task_states (nl-llm-cli-eval-state-task-state-data state)
                            :total (nl-llm-cli-eval-state-total state)
                            :correct (nl-llm-cli-eval-state-correct state)
                            :total_time (nl-llm-cli-eval-state-total-time state)
                            :cases (nl-llm-cli-eval-state-cases state))))
            (let ((json-false :false) (json-null :null))
              (princ (concat "L|" (json-encode (normalize-json snapshot)) "\n")))))
      (delete-file path))))
'''.replace("FIXTURES", encoded)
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
    return [json.loads(line[2:]) for line in result.stdout.splitlines() if line.startswith("L|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        events = make_events(seed, args.cases)
        fixtures, expected = reference_rows(events)
        actual = lisp_rows(args.runner, fixtures)
        failures = [(i, x, y) for i, (x, y) in enumerate(zip(expected, actual)) if x != y]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(events)
        mismatches += len(failures)
        print(f"eval_load_cases={len(events)} seed={seed} mismatches={len(failures)}")
        for i, want, got in failures[:2]:
            print(f"  case={i} expected={want!r} actual={got!r}")
    print(f"eval_load_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
