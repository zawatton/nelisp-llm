#!/usr/bin/env python3
"""Capture the unsupported-model /infill result from llama.cpp b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

body = {"input_prefix": "", "input_suffix": "", "n_predict": 0, "stream": False}
request = urllib.request.Request(
    "http://127.0.0.1:18082/infill", data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=10) as response:
        status = response.status
        payload = json.loads(response.read())
except urllib.error.HTTPError as error:
    status = error.code
    payload = json.loads(error.read())
record = {"method": "POST", "path": "/infill", "request": body,
          "status": status, "body": payload}
Path("test/fixtures/server-infill-unsupported.json").write_text(
    json.dumps(record, indent=2) + "\n")
print("reference /infill unsupported-model fixture captured")
