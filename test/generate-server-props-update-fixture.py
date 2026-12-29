#!/usr/bin/env python3
"""Capture disabled global-properties update response from b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

body = {"temperature": 0.5}
request = urllib.request.Request(
    "http://127.0.0.1:18082/props", data=json.dumps(body).encode(), method="POST",
    headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(request, timeout=10) as response:
        status, payload = response.status, json.loads(response.read())
except urllib.error.HTTPError as error:
    status, payload = error.code, json.loads(error.read())
Path("test/fixtures/server-props-update-disabled.json").write_text(
    json.dumps({"method": "POST", "path": "/props", "request": body,
                "status": status, "body": payload}, indent=2) + "\n")
print("reference disabled props-update fixture captured")
