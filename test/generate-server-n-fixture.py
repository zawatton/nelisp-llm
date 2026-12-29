#!/usr/bin/env python3
"""Capture OpenAI `n` schema behavior from llama.cpp b13726."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18089")
parser.add_argument("--output", default="test/fixtures/server-n.json")
args = parser.parse_args()
values = [
    ("omitted", None, False), ("null", None, True), ("true", True, True),
    ("false", False, True), ("minus-one", -1, True), ("zero", 0, True),
    ("one", 1, True), ("fraction-one-half", 1.5, True),
    ("fraction-two-half", 2.5, True), ("four", 4, True),
    ("fraction-four-nine", 4.9, True), ("five", 5, True),
    ("string", "2", True), ("array", [], True), ("object", {}, True),
    ("int32-wrap-zero", 4294967296, True),
    ("int32-wrap-one", 4294967297, True),
    ("uint64-max", 18446744073709551615, True),
    ("uint64-overflow", 18446744073709551616, True),
    ("int64-min", -9223372036854775808, True),
    ("int64-underflow", -9223372036854775809, True),
    ("float-overflow", 1e20, True), ("float-underflow", -1e20, True),
]
records, errors = [], []
for name, value, present in values:
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}
    if present:
        body["n"] = value
    request = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as response:
        status, result = response.code, json.loads(response.read())
    record = {"name": name, "request": body, "status": status}
    if status == 200:
        record["choices"] = len(result.get("choices", []))
    else:
        key = json.dumps(result, sort_keys=True, separators=(",", ":"))
        if key not in {json.dumps(x, sort_keys=True, separators=(",", ":")) for x in errors}:
            errors.append(result)
        record["expected_id"] = next(i for i, x in enumerate(errors)
            if json.dumps(x, sort_keys=True, separators=(",", ":")) == key)
    records.append(record)
Path(args.output).write_text(json.dumps({"expected": errors, "cases": records},
    separators=(",", ":")) + "\n")
print(f"captured {len(records)} b13726 n schema cases: {args.output}")
