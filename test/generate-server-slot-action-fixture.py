#!/usr/bin/env python3
"""Capture disabled slot-action response from llama.cpp b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

request = urllib.request.Request(
    "http://127.0.0.1:18082/slots/0?action=erase", method="POST",
    headers={"Authorization": "Bearer fixture-key"})
try:
    with urllib.request.urlopen(request, timeout=10) as response:
        status, payload = response.status, json.loads(response.read())
except urllib.error.HTTPError as error:
    status, payload = error.code, json.loads(error.read())
Path("test/fixtures/server-slot-action-disabled.json").write_text(
    json.dumps({"method": "POST", "path": "/slots/0", "status": status,
                "body": payload}, indent=2) + "\n")
print("reference disabled slot-action fixture captured")
