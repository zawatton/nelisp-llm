#!/usr/bin/env python3
"""Capture the idle /slots response from llama.cpp b13726."""
import json
import urllib.request
from pathlib import Path

request = urllib.request.Request(
    "http://127.0.0.1:18082/slots",
    headers={"Authorization": "Bearer fixture-key"})
with urllib.request.urlopen(request, timeout=10) as response:
    record = {"method": "GET", "path": "/slots", "status": response.status,
              "body": json.loads(response.read())}
Path("test/fixtures/server-slots-idle.json").write_text(
    json.dumps(record, indent=2) + "\n")
print("reference idle slot fixture captured")
