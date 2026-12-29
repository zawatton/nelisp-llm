#!/usr/bin/env python3
"""Capture n_probs alias conversion from llama.cpp b13726."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18092")
parser.add_argument("--output", default="test/fixtures/server-n-probs-schema.json")
args = parser.parse_args()
requests = [
    ("no-alias", {}), ("logprobs-null", {"logprobs": None}),
    ("logprobs-true", {"logprobs": True}),
    ("logprobs-false", {"logprobs": False}),
    ("logprobs-fraction", {"logprobs": 2.5}),
    ("logprobs-negative", {"logprobs": -2}),
    ("logprobs-int32-overflow", {"logprobs": 2147483648}),
    ("logprobs-wrap-zero", {"logprobs": 4294967296}),
    ("n-probs-wins", {"n_probs": 2, "logprobs": 3}),
    ("null-n-probs-falls-through", {"n_probs": None, "logprobs": 2}),
    ("n-probs-type-error-wins", {"n_probs": "bad", "logprobs": 2}),
    ("n-probs-null-logprobs-null", {"n_probs": None, "logprobs": None}),
    ("logprobs-string", {"logprobs": "many"}),
    ("logprobs-array", {"logprobs": []}),
    ("logprobs-object", {"logprobs": {}}),
    ("n-probs-string", {"n_probs": "many"}),
]
records, errors = [], []
def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
for name, fields in requests:
    body = {"prompt": "x", **fields}
    req = urllib.request.Request(args.base_url.rstrip("/") + "/completion",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as response:
        status, result = response.code, json.loads(response.read())
    record = {"name": name, "request": body, "status": status}
    if status == 200:
        record["n_probs"] = result["generation_settings"]["n_probs"]
    else:
        if key(result) not in [key(item) for item in errors]:
            errors.append(result)
        record["expected_id"] = next(i for i, item in enumerate(errors) if key(item) == key(result))
    records.append(record)
Path(args.output).write_text(json.dumps({"expected": errors, "cases": records},
    separators=(",", ":")) + "\n")
print(f"captured {len(records)} b13726 n_probs alias cases: {args.output}")
