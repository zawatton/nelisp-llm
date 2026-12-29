#!/usr/bin/env python3
"""Capture chat logprobs conversion behavior from llama.cpp b13726."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18094")
parser.add_argument("--output", default="test/fixtures/server-chat-logprobs.json")
args = parser.parse_args()
cases = [
    ("omitted", {}), ("null", {"logprobs": None}),
    ("false", {"logprobs": False}), ("zero", {"logprobs": 0}),
    ("true-default-top", {"logprobs": True}),
    ("positive-number-default-top", {"logprobs": 2}),
    ("fractional-bool", {"logprobs": 0.5}),
    ("string-logprobs", {"logprobs": "true"}),
    ("array-logprobs", {"logprobs": []}),
    ("object-logprobs", {"logprobs": {}}),
    ("true-top-null", {"logprobs": True, "top_logprobs": None}),
    ("true-top-false", {"logprobs": True, "top_logprobs": False}),
    ("true-top-true", {"logprobs": True, "top_logprobs": True}),
    ("true-top-fraction", {"logprobs": True, "top_logprobs": 1.5}),
    ("true-top-zero", {"logprobs": True, "top_logprobs": 0}),
    ("true-top-five", {"logprobs": True, "top_logprobs": 5}),
    ("true-top-string", {"logprobs": True, "top_logprobs": "many"}),
    ("true-top-array", {"logprobs": True, "top_logprobs": []}),
    ("true-top-object", {"logprobs": True, "top_logprobs": {}}),
    ("true-top-overflow", {"logprobs": True, "top_logprobs": 4294967297}),
    ("false-top-requires-true", {"logprobs": False, "top_logprobs": 1}),
    ("zero-top-requires-true", {"logprobs": 0, "top_logprobs": 1}),
    ("truthy-number-tools-stream", {"logprobs": 2, "top_logprobs": 1, "stream": True, "tools": [{"type": "function", "function": {"name": "f"}}]}),
]
records, errors = [], []
def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
for name, fields in cases:
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1, **fields}
    req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as response:
        status, result = response.code, json.loads(response.read())
    record = {"name": name, "request": body, "status": status}
    if status == 200:
        choices = result.get("choices", [])
        logs = choices[0].get("logprobs") if choices else None
        content = logs.get("content", []) if isinstance(logs, dict) else []
        record["top_counts"] = [len(item.get("top_logprobs", [])) for item in content]
    else:
        if key(result) not in [key(item) for item in errors]:
            errors.append(result)
        record["expected_id"] = next(i for i, item in enumerate(errors) if key(item) == key(result))
    records.append(record)
Path(args.output).write_text(json.dumps({"expected": errors, "cases": records},
    separators=(",", ":")) + "\n")
print(f"captured {len(records)} b13726 chat logprobs cases: {args.output}")
