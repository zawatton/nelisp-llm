#!/usr/bin/env python3
"""Capture deterministic enabled-slot validation errors from b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [
    ("/slots/0?action=unknown", {}),
    ("/slots/9?action=erase", {}),
    ("/slots/0?action=save", {"filename": "../escape.bin"}),
    ("/slots/0?action=save", {}),
    ("/slots/0?action=restore", {"filename": None}),
    ("/slots/0?action=restore", {"filename": 4}),
]
records = []
for path, body in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18083" + path,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    records.append({"method": "POST", "path": path, "request": body,
                    "status": status, "body": payload})
Path("test/fixtures/server-slot-validation.json").write_text(
    json.dumps({"cases": records}, indent=2) + "\n")
print("captured enabled slot validation errors")
