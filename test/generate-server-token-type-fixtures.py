#!/usr/bin/env python3
"""Capture selected token utility JSON type errors from b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [("/tokenize", {"content": 1}),
         ("/tokenize", {"content": None}),
         ("/tokenize", {"content": []}),
         ("/detokenize", {"tokens": None}),
         ("/detokenize", {"tokens": "abc"}),
         ("/detokenize", {"tokens": [1, "2"]}),
         ("/detokenize", {"tokens": [-1]}),
         ("/detokenize", {"tokens": [8]}),
         ("/detokenize", {"tokens": [999]})]
records = []
for path, body in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18082" + path, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "POST", "path": path, "request": body,
                    "status": status, "body": payload})
Path("test/fixtures/server-token-type-errors.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print("reference token type errors captured")
