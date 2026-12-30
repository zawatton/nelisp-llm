#!/usr/bin/env python3
"""Compare portable dump-data state materialization with b13726 EvalState.dump."""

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


def reference_state():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    functions = [methods[name] for name in ("dump", "get_case", "accuracy_ci")]
    functions.append(next(node for node in tree.body
                          if isinstance(node, ast.FunctionDef) and node.name == "wilson_interval"))
    for function in functions:
        function.returns = None
        for arg in function.args.args:
            arg.annotation = None
    namespace = {"json": json, "threading": __import__("threading"),
                 "sqrt": __import__("math").sqrt,
                 "Path": Path, "SERVER_ERROR": "server_error"}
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

        def dump_html(self, tasks_to_save, all_cases):
            pass

    return State, Dataset


def make_cases(seed, count):
    rng = random.Random(seed ^ 0xD00D)
    strings = ("", "plain", "multi\nline", "λ 🎵", "<tag>&'\"", "x" * 80)
    statuses = ("ok", "pending", "server_error", "cancelled")
    events = []
    for i in range(count):
        dataset = rng.choice(("fixture", "code_suite", "with_under_scores"))
        task_count = rng.randrange(0, 9)
        tasks = [(rng.randrange(0, 8), f"{dataset}_{rng.randrange(4):03}_{j:03}")
                 for j in range(task_count)]
        if task_count and rng.randrange(4) == 0:
            tasks.append(tasks[-1])
        all_tasks = tasks if rng.randrange(4) else []
        rows = {}
        for _index, task_id in tasks:
            if rng.randrange(3):
                rows[task_id] = {
                    "task_id": task_id, "prompt": rng.choice(strings),
                    "expected": rng.choice(strings), "question_text": rng.choice(strings),
                    "response": rng.choice((None, *strings)), "answer": rng.choice((None, *strings)),
                    "grader_log": {"reason": rng.choice(strings)},
                    "correct": bool(rng.randrange(2)), "status": rng.choice(statuses),
                    "tokens": rng.choice((None, 0, 1, 99)),
                    "tps_gen": rng.choice((None, 0.0, 1.25, 99.9)),
                    "t_gen_ms": rng.choice((None, 0.0, 4.5, 1000.25)),
                    "reasoning_content": rng.choice((None, *strings)),
                    "server_name": rng.choice((None, "", "srv-λ")),
                    "chunk_idx": rng.randrange(4), "problem_idx": rng.randrange(8),
                }
        events.append({
            "dataset": dataset, "model": rng.choice((None, "model-λ", "")),
            "total": rng.randrange(200), "correct": rng.randrange(200),
            "time": rng.choice((0.0, 0.1, 3.5, 100.25)),
            "sampling": {"temperature": rng.choice((None, 0.0, 0.5)),
                         "top_k": rng.choice((None, 1, 40))},
            "tasks": tasks, "all_tasks": all_tasks, "cases": rows,
            "record": tuple(rng.choice(strings) for _ in range(3)),
        })
    return events


def reference_rows(events):
    State, Dataset = reference_state()
    output = []
    for event in events:
        state = State()
        state.dataset_type = event["dataset"]
        state.dataset = Dataset(event["record"])
        state.tasks = event["tasks"]
        state.all_tasks = event["all_tasks"]
        state.task_states = {"cases": event["cases"]}
        state.total = event["total"]
        state.correct = event["correct"]
        state.total_time = event["time"]
        state.sampling_config = event["sampling"]
        state.model_name = event["model"]
        state._lock = __import__("threading").Lock()
        with tempfile.TemporaryDirectory() as directory:
            state.output_file = Path(directory) / "state.json"
            state.dump()
            output.append(json.loads(state.output_file.read_text(encoding="utf-8")))
    return output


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
        "(" + " ".join((elisp(event["dataset"]), elisp(event["model"]),
                         elisp(event["total"]), elisp(event["correct"]),
                         elisp(event["time"]), elisp(event["sampling"]),
                         "(" + " ".join(f"({index} . {elisp(task_id)})"
                                        for index, task_id in event["tasks"]) + ")",
                         "(" + " ".join(f"({index} . {elisp(task_id)})"
                                        for index, task_id in event["all_tasks"]) + ")",
                         "(" + " ".join(f"({elisp(task_id)} {elisp(row)})"
                                        for task_id, row in event["cases"].items()) + ")",
                         *map(elisp, event["record"]))) + ")"
        for event in events) + ")"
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
(dolist (event 'EVENTS)
  (let* ((record (list (nth 9 event) (nth 10 event) (nth 11 event)))
         (dataset (list :get-question (lambda (_index) record)
                        :get-question-text (lambda (value) (nth 0 value))
                        :get-prompt (lambda (value) (nth 1 value))
                        :get-answer (lambda (value) (nth 2 value))))
         (state (nl-llm-cli-eval-state-new (nth 0 event) (nth 5 event) (nth 1 event) dataset)))
    (setf (nl-llm-cli-eval-state-total state) (nth 2 event)
          (nl-llm-cli-eval-state-correct state) (nth 3 event)
          (nl-llm-cli-eval-state-total-time state) (nth 4 event)
          (nl-llm-cli-eval-state-tasks state) (nth 6 event)
          (nl-llm-cli-eval-state-all-tasks state) (nth 7 event)
          (nl-llm-cli-eval-state-output-file state) "/tmp/nl-llm-cli-dump-data-test.json")
    (dolist (row (nth 8 event))
      (puthash (car row) (cadr row) (nl-llm-cli-eval-state-cases state)))
    (let ((json-object-type 'hash-table) (json-key-type 'string)
          (json-false :false) (json-null :null))
      (nl-llm-cli-eval-state-dump state)
      (let ((saved (nl-llm-cli--json-read-file "/tmp/nl-llm-cli-dump-data-test.json")))
        (princ (concat "D|" (json-encode (normalize-json saved)) "\n")))
      (delete-file "/tmp/nl-llm-cli-dump-data-test.json")
      (delete-file "/tmp/nl-llm-cli-dump-data-test.json.html"))))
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
        raise RuntimeError(result.stderr[-1200:])
    return [json.loads(line[2:]) for line in result.stdout.splitlines() if line.startswith("D|")]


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
        print(f"eval_dump_data_cases={len(events)} seed={seed} mismatches={len(failures)}")
        for i, expected_row, actual_row in failures[:2]:
            print(f"  case={i} expected={expected_row!r} actual={actual_row!r}")
    print(f"eval_dump_data_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
