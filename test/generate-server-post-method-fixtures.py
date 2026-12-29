#!/usr/bin/env python3
"""Capture GET method errors for POST-only routes from b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

cases = []
for path in ("/completion", "/v1/completions", "/v1/chat/completions", "/tokenize"):
    request = urllib.request.Request(
        "http://127.0.0.1:18082" + path, method="GET",
        headers={"Authorization": "Bearer fixture-key"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    cases.append({"method": "GET", "path": path, "status": status, "body": payload})
Path("test/fixtures/server-post-only-methods.json").write_text(
    json.dumps({"cases": cases}, indent=2) + "\n")
print("reference POST-only method errors captured")
