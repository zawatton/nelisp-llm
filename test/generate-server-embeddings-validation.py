#!/usr/bin/env python3
"""Capture enabled embedding validation errors from llama.cpp b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [
    {},
    {"input": "hello", "encoding_format": "bad"},
    {"input": "hello", "encoding_format": 4},
    {"input": ""},
    {"input": []},
    {"input": None},
    {"input": 3},
    {"input": [None]},
    {"input": {"prompt_string": 4}},
    {"input": "hello", "encoding_format": "base64"},
]
records = []
for body in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18084/v1/embeddings",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "POST", "path": "/v1/embeddings",
                    "request": body, "status": status, "body": payload})
Path("test/fixtures/server-embeddings-validation.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print(f"captured {len(records)} embeddings validation cases from b13726")
