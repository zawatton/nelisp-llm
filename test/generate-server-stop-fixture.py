#!/usr/bin/env python3
"""Capture stop-string behavior from llama.cpp b13726."""
import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18101")
parser.add_argument("--output", default="test/fixtures/server-stop.json")
args = parser.parse_args()

cases = [
    ("string", "7"),
    ("array_one", ["7"]),
    ("spans_tokens", ["77"]),
    ("multiple", ["8", "77"]),
    ("earliest_completion", ["77", "7"]),
    ("no_match", ["5"]),
    ("array_null", [None]),
    ("array_object", [{}]),
    ("array_array", [[]]),
]
seeds = [3, 17, 29, 42, 81, 127, 313, 512, 1024, 2027, 9001]
print("random stop seeds: " + ", ".join(map(str, seeds)))
for seed in seeds:
    rng = random.Random(seed)
    for index in range(100):
        shape = index % 6
        alphabet = "78xyz"
        if shape == 0:
            stop = None
        elif shape == 1:
            stop = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5)))
        elif shape == 2:
            stop = ["".join(rng.choice(alphabet)
                           for _ in range(rng.randint(1, 5)))]
        elif shape == 3:
            stop = ["".join(rng.choice(alphabet)
                           for _ in range(rng.randint(1, 4)))
                    for _ in range(rng.randint(2, 4))]
        elif shape == 4:
            stop = []
        else:
            stop = ["", "".join(rng.choice(alphabet)
                               for _ in range(rng.randint(1, 4))), "7"]
        cases.append((f"seed-{seed}-case-{index}", stop))

records = []
for name, stop in cases:
    body = {"prompt": "hi", "n_predict": 5, "temperature": 0,
            "seed": 42, "stop": stop}
    if stop is None:
        body.pop("stop")
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.loads(response.read())
    records.append({
        "name": name,
        "has_stop": stop is not None,
        "stop": stop,
        "expected": {
            "content": result["content"],
            "tokens_predicted": result["tokens_predicted"],
            "stop_type": result["stop_type"],
            "stopping_word": result["stopping_word"],
            "predicted_n": result["timings"]["predicted_n"],
        },
    })

error_cases = []
for name, invalid_item in [
        ("number", 1), ("boolean", True), ("late-number", 1)]:
    stop = ["7", invalid_item] if name == "late-number" else [invalid_item]
    body = {"prompt": "hi", "n_predict": 2, "temperature": 0,
            "seed": 42, "stop": stop}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            status = response.status
            result = json.loads(response.read())
    except urllib.error.HTTPError as response:
        status = response.code
        result = json.loads(response.read())
    error_cases.append({"name": name, "stop": stop,
                        "status": status, "expected": result})

message_cases = []
for name, stop in [
        ("string", "7"), ("cross-token", ["77"]),
        ("no-match", ["5"]), ("top-number", 5),
        ("array-null", [None])]:
    body = {"model": "test", "max_tokens": 5, "temperature": 0,
            "seed": 42, "stop_sequences": stop,
            "messages": [{"role": "user", "content": "hi"}]}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/messages",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.loads(response.read())
    message_cases.append({
        "name": name,
        "stop_sequences": stop,
        "expected": {
            "stop_reason": result["stop_reason"],
            "stop_sequence": result["stop_sequence"],
            "output_tokens": result["usage"]["output_tokens"],
            "text": "".join(block.get("text", "") for block in result["content"]),
        },
    })

message_errors = []
for name, invalid_item in [("number", 1), ("boolean", True),
                           ("late-number", 1)]:
    stop = ["7", invalid_item] if name == "late-number" else [invalid_item]
    body = {"model": "test", "max_tokens": 2, "temperature": 0,
            "stop_sequences": stop,
            "messages": [{"role": "user", "content": "hi"}]}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/messages",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            status = response.status
            result = json.loads(response.read())
    except urllib.error.HTTPError as response:
        status = response.code
        result = json.loads(response.read())
    message_errors.append({"name": name, "stop_sequences": stop,
                           "status": status, "expected": result})

Path(args.output).write_text(json.dumps({"cases": records,
                                         "errors": error_cases,
                                         "messages": message_cases,
                                         "message_errors": message_errors},
                                        indent=1) + "\n")
print(f"captured {len(records)} stop, {len(error_cases)} error, "
      f"{len(message_cases)} Messages, and {len(message_errors)} Messages "
      f"error cases to {args.output}")
