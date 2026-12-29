#!/usr/bin/env python3
"""Capture deterministic /v1/responses validation errors from b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [{}, {"input": None}, {"input": 4},
         {"input": ["hello"]}, {"input": [{}]},
         {"input": [{"role": "user", "content":
                     [{"type": "input_text"}]}]},
         {"input": [{"type": "function_call", "name": "f",
                     "arguments": "{}"}]},
         {"input": [{"type": "function_call_output", "output": "result"}]},
         {"input": [{"type": "function_call_output", "call_id": "c",
                     "output": 4}]}]
records = []
for body in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18083/api/v1/responses", data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "POST", "path": "/v1/responses", "request": body,
                    "status": status, "body": payload})
Path("test/fixtures/server-responses-validation.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print("captured responses validation errors")
