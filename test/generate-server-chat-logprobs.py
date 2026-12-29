#!/usr/bin/env python3
"""Capture b13726 validation cases for chat completion logprobs."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [
    {"messages": [], "top_logprobs": 2},
    {"messages": [], "logprobs": True, "top_logprobs": 2,
     "tools": [{"type": "function", "function": {"name": "lookup"}}],
     "stream": True},
    {"messages": [], "logprobs": False, "top_logprobs": 1},
]
records = []
for body in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18083/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer fixture-key",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "POST", "path": "/v1/chat/completions",
                    "request": body, "status": status, "body": payload})
Path("test/fixtures/server-chat-logprobs-validation.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print(f"captured {len(records)} chat logprobs cases from b13726")
