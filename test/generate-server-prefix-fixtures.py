#!/usr/bin/env python3
"""Capture b13726 health routing with --api-prefix /api."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = ["/api/health", "/api/v1/health", "/health"]
records = []
for path in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18083" + path,
        headers={"Authorization": "Bearer fixture-key"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "GET", "path": path, "status": status,
                    "body": payload})
Path("test/fixtures/server-prefix.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print("captured api-prefix route cases")
