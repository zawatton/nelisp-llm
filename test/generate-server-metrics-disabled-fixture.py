#!/usr/bin/env python3
"""Capture the b13726 disabled metrics response."""
import json
import urllib.error
import urllib.request
from pathlib import Path

request = urllib.request.Request("http://127.0.0.1:18083/metrics",
                                 headers={"Authorization": "Bearer fixture-key"})
try:
    response = urllib.request.urlopen(request, timeout=10)
    status, body = response.status, json.loads(response.read())
except urllib.error.HTTPError as error:
    status, body = error.code, json.loads(error.read())
Path("test/fixtures/server-metrics-disabled.json").write_text(
    json.dumps({"status": status, "body": body}, separators=(",", ":")) + "\n")
print("reference disabled metrics fixture captured")
