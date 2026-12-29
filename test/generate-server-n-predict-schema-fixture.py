#!/usr/bin/env python3
"""Capture n_predict alias resolution from llama.cpp b13726."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18091")
parser.add_argument("--output", default="test/fixtures/server-n-predict-schema.json")
args = parser.parse_args()
requests = [
    ("no-alias", {}),
    ("max-tokens-null", {"max_tokens": None}),
    ("max-tokens-true", {"max_tokens": True}),
    ("max-tokens-false", {"max_tokens": False}),
    ("max-tokens-fraction", {"max_tokens": 2.5}),
    ("max-tokens-negative-one", {"max_tokens": -1}),
    ("max-tokens-negative-two", {"max_tokens": -2}),
    ("max-tokens-int32-max", {"max_tokens": 2147483647}),
    ("max-tokens-int32-overflow", {"max_tokens": 2147483648}),
    ("max-tokens-wrap-zero", {"max_tokens": 4294967296}),
    ("max-tokens-wrap-one", {"max_tokens": 4294967297}),
    ("max-tokens-uint64-max", {"max_tokens": 18446744073709551615}),
    ("max-tokens-uint64-overflow", {"max_tokens": 18446744073709551616}),
    ("n-predict-wins", {"n_predict": 2, "max_tokens": 5}),
    ("max-completion-wins", {"max_completion_tokens": 3, "max_tokens": 5}),
    ("null-n-predict-falls-through", {"n_predict": None, "max_tokens": 4}),
    ("null-max-completion-falls-through", {"max_completion_tokens": None, "max_tokens": 4}),
    ("n-predict-type-error-wins", {"n_predict": "bad", "max_tokens": 2}),
    ("max-completion-type-error", {"max_completion_tokens": "bad", "max_tokens": 2}),
    ("max-tokens-string", {"max_tokens": "words"}),
    ("max-tokens-array", {"max_tokens": []}),
    ("max-tokens-object", {"max_tokens": {}}),
    ("all-aliases-null", {"n_predict": None, "max_completion_tokens": None, "max_tokens": None}),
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
        record["n_predict"] = result["generation_settings"]["n_predict"]
    else:
        if key(result) not in [key(item) for item in errors]:
            errors.append(result)
        record["expected_id"] = next(i for i, item in enumerate(errors) if key(item) == key(result))
    records.append(record)
Path(args.output).write_text(json.dumps({"expected": errors, "cases": records},
    separators=(",", ":")) + "\n")
print(f"captured {len(records)} b13726 n_predict alias cases: {args.output}")
