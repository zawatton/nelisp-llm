#!/usr/bin/env python3
"""Compare the full evaluation HTML document with llama-eval b13726."""

import argparse
import ast
import hashlib
import json
import random
import subprocess
import tempfile
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/llama-ref/examples/llama-eval/llama-eval.py")
SEEDS = (552743, 655817, 823123, 991073, 1234567, 2345671, 3456787,
         4567891, 5678903, 6789019)


def reference_method():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "EvalState")
    methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
    functions = [methods[name] for name in ("dump_html", "_escape_html")]
    for function in functions:
        function.returns = None
        for arg in function.args.args:
            arg.annotation = None
    wilson = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "wilson_interval")
    wilson.returns = None
    for arg in wilson.args.args:
        arg.annotation = None
    namespace = {"json": json, "Path": Path, "sqrt": sqrt, "wilson_interval": None,
                 "SERVER_ERROR": "server_error"}
    exec(compile(ast.Module(body=[wilson, *functions], type_ignores=[]), str(SOURCE), "exec"), namespace)
    namespace["dump_html"].__globals__["wilson_interval"] = namespace["wilson_interval"]
    return namespace


def make_events(seed, count):
    rng = random.Random(seed ^ 0xD00F)
    text_values = ("", "plain", "λ café 🎵", "<tag> & 'quoted' \"text\"",
                   "line one\nline two", "x" * 120)
    dataset_types = ("hellaswag", "winogrande", "humaneval", "agentic")
    events = []
    for event_index in range(count):
        dataset = rng.choice(dataset_types)
        tasks = []
        cases = {}
        for task_index in range(rng.randrange(0, 8)):
            task_id = f"prob_{event_index}_{task_index}"
            tasks.append((rng.randrange(100), task_id))
            status = rng.choice(("ok", "pending", "server_error", "cancelled", "error"))
            log = rng.choice(({}, {"reason": "failed <grading> & retry"},
                              {"transcript": f"logs/{task_id}.json", "reason": "ok"},
                              {"nested": {"unicode": "雪🎵", "values": [1, None, True]}}))
            cases[task_id] = {
                "status": status, "expected": rng.choice(text_values),
                "answer": rng.choice((None, *text_values)),
                "correct": bool(rng.randrange(2)),
                "response": rng.choice((None, *text_values)),
                "prompt": rng.choice((None, *text_values)),
                "grader_log": log,
                "tokens": rng.choice((None, 0, 1, 30, 128)),
                "tps_gen": rng.choice((None, 0.0, 1.25, 99.9)),
                "t_gen_ms": rng.choice((None, 0.0, 5.5, 1000.0)),
                "reasoning_content": rng.choice((None, "", "<think>λ</think>")),
                "server_name": rng.choice((None, "", "srv λ")),
                "problem_idx": rng.choice((None, 0, 1, 3, 12)),
            }
        sampling = {"temperature": rng.choice((None, 0.0, 0.7)),
                    "top_k": rng.choice((None, 1, 40)),
                    "reasoning_effort": rng.choice((None, "low", "high"))}
        events.append((dataset, rng.choice((None, "model <&>")),
                       rng.choice((0.0, 1.25, 12.5)), sampling, tasks, cases))
    return events


def reference_docs(events):
    ns = reference_method()
    docs = []
    with tempfile.TemporaryDirectory() as directory:
        for index, event in enumerate(events):
            dataset, model, total_time, sampling, tasks, cases = event
            state = type("State", (), {})()
            state.dataset_type = dataset
            state.model_name = model
            state.total_time = total_time
            state.sampling_config = sampling
            state.output_file = Path(directory) / f"state-{index}.json"
            state._escape_html = ns["_escape_html"].__get__(state)
            ns["dump_html"](state, tasks, cases)
            document = Path(str(state.output_file) + ".html").read_text(encoding="utf-8")
            docs.append(hashlib.sha256(document.encode("utf-8")).hexdigest())
    return docs


def elisp(value):
    if value is None:
        return "nil"
    if value is True:
        return "t"
    if value is False:
        return "nil"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        if not value:
            return "(:json-empty-object)"
        return "(" + " ".join(f":{key} {elisp(item)}" for key, item in value.items()) + ")"
    if isinstance(value, list):
        return "[" + " ".join(elisp(item) for item in value) + "]"
    return repr(value)


def lisp_docs(runner, events):
    encoded_events = []
    for dataset, model, total_time, sampling, tasks, cases in events:
        encoded_tasks = "(" + " ".join(f"({index} . {elisp(task_id)})" for index, task_id in tasks) + ")"
        encoded_cases = "(" + " ".join(f"({elisp(task_id)} {elisp(case)})" for task_id, case in cases.items()) + ")"
        encoded_events.append(f"({elisp(dataset)} {elisp(model)} {elisp(total_time)} {elisp(sampling)} {encoded_tasks} {encoded_cases})")
    form = r'''(dolist (event 'EVENTS)
  (let* ((dataset (nth 0 event))
         (state (nl-llm-cli-eval-state-new dataset (nth 3 event) (nth 1 event) nil "/tmp/nl-llm-eval-state"))
         (tasks (nth 4 event))
         (cases (make-hash-table :test 'equal)))
    (setf (nl-llm-cli-eval-state-total-time state) (nth 2 event))
    (dolist (pair (nth 5 event))
      (puthash (car pair) (cadr pair) cases))
    (let ((html (nl-llm-cli-eval-state-dump-html state tasks cases)))
      (princ (concat "A|" (secure-hash 'sha256 html) "\n")))))
'''.replace("EVENTS", "(" + " ".join(encoded_events) + ")")
    script = ("(load-file " + json.dumps(str(ROOT / "lisp/nl-llm-cli.el")) + ")\n" + form)
    with tempfile.NamedTemporaryFile("w", suffix=".el", encoding="utf-8") as file:
        file.write(script)
        file.flush()
        command = ([runner, "--load", file.name] if Path(runner).name == "nelisp"
                   else [runner, "-Q", "--batch", "-L", str(ROOT / "lisp"), "-l", file.name])
        result = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                                capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:])
    return [line[2:] for line in result.stdout.splitlines() if line.startswith("A|")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    total = mismatches = 0
    for seed in map(int, args.seeds.split(",")):
        events = make_events(seed, args.cases)
        expected = reference_docs(events)
        actual = lisp_docs(args.runner, events)
        failures = [(i, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        if len(expected) != len(actual):
            failures.append((-1, str(len(expected)), str(len(actual))))
        total += len(events)
        mismatches += len(failures)
        print(f"eval_html_cases={len(events)} seed={seed} mismatches={len(failures)}")
        for i, want, got in failures[:2]:
            at = next((j for j, (a, b) in enumerate(zip(want, got)) if a != b),
                      min(len(want), len(got)))
            print(f"  case={i} offset={at} expected={want[max(0, at-60):at+120]!r} actual={got[max(0, at-60):at+120]!r}")
    print(f"eval_html_total={total} mismatches={mismatches}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
