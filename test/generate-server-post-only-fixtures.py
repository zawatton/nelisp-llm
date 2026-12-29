#!/usr/bin/env python3
"""Capture GET requests to POST-only b13726 server endpoints."""
import json
import urllib.error
import urllib.request
from pathlib import Path

PATHS = ["/detokenize", "/apply-template", "/infill", "/v1/embeddings",
         "/rerank", "/v1/responses", "/v1/messages",
         "/v1/messages/count_tokens", "/slots/0?action=erase"]
records = []
for path in PATHS:
    request = urllib.request.Request(
        "http://127.0.0.1:18083" + path,
        headers={"Authorization": "Bearer fixture-key"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "GET", "path": path, "request": None,
                    "status": status, "body": payload})
Path("test/fixtures/server-post-only.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print("captured POST-only method errors")
