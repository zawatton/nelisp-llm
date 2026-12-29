#!/usr/bin/env python3
"""Capture deterministic zero-token completion option normalization."""
import json
import urllib.request
from pathlib import Path

body = {"prompt": "", "n_predict": 0, "temperature": 0.25, "top_k": 7,
        "top_p": 0.75, "min_p": 0.125, "seed": 11, "stop": ["END"],
        "n_probs": 2, "ignore_eos": True}
request = urllib.request.Request(
    "http://127.0.0.1:18082/completion", data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=10) as response:
    status = response.status
    result = json.loads(response.read())
assert result["id_slot"] == 0, "restart reference server before capturing this fixture"
Path("test/fixtures/server-completion-options-zero.json").write_text(
    json.dumps({"method": "POST", "path": "/completion", "request": body,
                "status": status, "body": result}, indent=2) + "\n")
print("reference zero-token completion options captured")
