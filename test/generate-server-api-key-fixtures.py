#!/usr/bin/env python3
"""Capture b13726 API key header behavior."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [
    ("missing", {}),
    ("raw authorization", {"Authorization": "fixture-key"}),
    ("bearer authorization", {"Authorization": "Bearer fixture-key"}),
    ("anthropic header", {"X-Api-Key": "fixture-key"}),
    ("wrong authorization takes precedence", {
        "Authorization": "wrong", "X-Api-Key": "fixture-key"}),
]
records = []
for name, headers in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18083/detokenize", data=b'{"tokens":[]}',
        headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"name": name, "method": "POST", "path": "/detokenize",
                    "request": {"tokens": []}, "headers": headers,
                    "status": status, "body": payload})
Path("test/fixtures/server-api-key.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print("captured API key header cases")
