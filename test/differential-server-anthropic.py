#!/usr/bin/env python3
"""Compare broad Anthropic request shapes with the b13726 converter library."""
import argparse
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path, default=Path("/tmp/llama-ref"))
parser.add_argument("--seeds", nargs="+", type=int,
                    default=[1, 7, 42, 103, 2025, 4099, 8191, 12037, 65535, 104729, 999983])
parser.add_argument("--cases-per-seed", type=int, default=100)
args = parser.parse_args()

def make_case(rng: random.Random, index: int) -> dict:
    case = {"messages": [{"role": "user", "content": rng.choice(
        ["hello", "question?", "café🙂", "line one\nline two"])}]}
    shape = index % 10
    if shape == 1:
        case["system"] = rng.choice(["Be brief.", "x-anthropic-billing-header: cc=2; cch=abcde;Hi."])
    elif shape == 2:
        case["system"] = [{"type": "text", "text": "Rules "},
                          {"type": "ignored", "text": "skip"},
                          {"type": "text", "text": str(rng.randrange(10))}]
    elif shape == 3:
        blocks = [{"type": "text", "text": rng.choice(["before", "", "é"])}]
        blocks += [{"type": "thinking", "thinking": rng.choice(["hmm", "", "plan"])}]
        blocks += [{"type": "tool_use", "id": f"toolu_{rng.randrange(8)}",
                    "name": rng.choice(["find", "lookup", "save"]),
                    "input": rng.choice([{}, {"b": 2, "a": 1}, {"value": "é🙂"}, [1, False]])}]
        case["messages"].append({"role": "assistant", "content": blocks})
    elif shape == 4:
        image = rng.choice([
            {"type": "base64", "media_type": "image/png", "data": "YWJj"},
            {"type": "url", "url": "https://example.test/image.png"},
            {"type": "unknown"},
        ])
        case["messages"].append({"role": "user", "content": [
            {"type": "image", "source": image},
            {"type": "text", "text": "caption"},
        ]})
    elif shape == 5:
        result = rng.choice([
            "plain result",
            [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            [{"type": "image", "source": {"type": "url", "url": "https://e.test/i"}}],
            [{"type": "tool_reference", "tool_name": "lookup"}],
        ])
        case["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": result},
        ]})
    elif shape == 6:
        case.update({"max_tokens": rng.randrange(0, 32),
                     "temperature": rng.choice([0.0, 0.25, 1.0]),
                     "top_p": rng.choice([0.1, 0.75, 1.0]),
                     "top_k": rng.choice([0, 1, 40]),
                     "stop_sequences": rng.choice([[], ["END"], ["\n", "stop"]]),
                     "stream": rng.choice([True, False]),
                     "id_slot": rng.randrange(4)})
    elif shape == 7:
        case["tools"] = [{"name": "lookup", "description": "Find one",
                          "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
                          "defer_loading": rng.choice([True, False])}]
        case["tool_choice"] = rng.choice([{"type": "auto"}, {"type": "any"},
                                           {"type": "tool", "name": "lookup"},
                                           {"type": "unknown"}])
    elif shape == 8:
        case["thinking"] = rng.choice([{"type": "enabled", "budget_tokens": rng.randrange(1, 100)},
                                        {"type": "disabled"}])
        case["output_config"] = {"effort": rng.choice(["low", "medium", "high", ""])}
        case["metadata"] = {"user_id": rng.choice(["u", "", "caller-2"])}
        case["chat_template_kwargs"] = {"reasoning_effort": rng.choice(["low", "high"])}
    elif shape == 9:
        case["extra_params"] = rng.choice([
            {"seed": rng.randrange(0, 1000), "min_p": 0.03},
            {"top_p": 0.4, "max_tokens": 5},
            {"stop": ["x"], "repeat_penalty": 1.1},
        ])
    return case

cases = []
for seed in args.seeds:
    print(f"seed={seed}")
    rng = random.Random(seed)
    for index in range(args.cases_per_seed):
        cases.append({"seed": seed, "index": index, "request": make_case(rng, index)})

source = args.reference / "src"
library = args.reference / "build/bin"
include = [source / "include", source / "ggml/include", source / "tools/mtmd",
           source, source / "tools/server", source / "common"]
cpp_source = Path(__file__).with_name("server-anthropic-conversion-reference.cpp")
elisp = '''
(require 'nl-llm-server)
(with-temp-buffer
  (insert-file-contents "/dev/stdin")
  (goto-char (point-min))
  (while (< (point) (point-max))
    (let ((end (line-end-position)))
      (unless (= end (point))
        (let* ((body (nl-llm-server--parse-json (buffer-substring-no-properties (point) end)))
               (messages (nl-llm-server--anthropic-messages body))
               (params (nl-llm-server--anthropic-generation-params body)))
          (princ (nl-llm-server--json-dump (list :messages messages :params params)))
          (princ "\\n")))
      (forward-line 1))))
'''

def param_projection(converted: dict) -> dict:
    key_map = {"max_tokens": "n_predict", "top_p": "top-p", "top_k": "top-k",
               "stop_sequences": "stop", "chat_template_kwargs": "chat-template-kwargs",
               "id_slot": "id-slot", "thinking_budget_tokens": "thinking-budget-tokens",
               "reasoning_effort": "reasoning-effort", "__metadata_user_id": "metadata-user-id"}
    params = {"n_predict": 4096}
    for key, value in converted.items():
        if key != "messages":
            params[key_map.get(key, key.replace("_", "-"))] = value
    return params

with tempfile.TemporaryDirectory(prefix="llm-anthropic-diff-") as directory:
    directory = Path(directory)
    executable = directory / "reference-convert"
    emacs_source = directory / "random-reference.el"
    command = ["g++", "-std=c++17", *[f"-I{path}" for path in include], str(cpp_source),
               f"-L{library}", f"-Wl,-rpath,{library}", "-lllama-server-impl",
               "-lllama-common", "-o", str(executable)]
    subprocess.run(command, check=True)
    emacs_source.write_text(elisp)
    wire = "".join(json.dumps(case["request"], separators=(",", ":")) + "\n" for case in cases)
    ref = subprocess.run([str(executable)], input=wire, text=True, capture_output=True,
                         check=True, env={"LD_LIBRARY_PATH": str(library)})
    emacs = os.environ.get("EMACS", "emacs")
    ours = subprocess.run([emacs, "-Q", "--batch", "-L", str(Path(__file__).parents[1] / "lisp"),
                           "-l", str(emacs_source)], input=wire, text=True, capture_output=True,
                          check=True)
reference_rows = [json.loads(line) for line in ref.stdout.splitlines()]
actual_rows = [json.loads(line) for line in ours.stdout.splitlines()]
if len(reference_rows) != len(cases) or len(actual_rows) != len(cases):
    raise SystemExit(f"row count mismatch: cases={len(cases)} ref={len(reference_rows)} ours={len(actual_rows)}\n{ours.stderr}")
for case, reference, actual in zip(cases, reference_rows, actual_rows, strict=True):
    expected_params = param_projection(reference)
    if reference["messages"] != actual["messages"] or expected_params != actual["params"]:
        print(f"mismatch seed={case['seed']} index={case['index']}")
        print("request=" + json.dumps(case["request"], ensure_ascii=False, sort_keys=True))
        print("expected=" + json.dumps({"messages": reference["messages"], "params": expected_params}, ensure_ascii=False))
        print("actual=" + json.dumps(actual, ensure_ascii=False))
        raise SystemExit(1)
print(f"matched {len(cases)} Anthropic conversion cases across {len(args.seeds)} seeds")
