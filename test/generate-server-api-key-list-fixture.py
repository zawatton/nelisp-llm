#!/usr/bin/env python3
"""Capture comma-separated API-key behavior from a configured b13726 server."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18084")
parser.add_argument("--output", default="test/fixtures/server-api-key-list.json")
args = parser.parse_args()
cases = [
    ("bearer-first", {"Authorization": "Bearer first"}),
    ("x-api-key-second", {"X-Api-Key": "second"}),
    ("invalid", {"Authorization": "Bearer wrong"}),
    ("missing", {}),
]
records = []
for name, headers in cases:
    request = urllib.request.Request(args.base_url + "/props", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        body = None
    records.append({"case": name, "headers": headers, "status": status,
                    "error": body.get("error") if isinstance(body, dict) else None})
Path(args.output).write_text(json.dumps({"cases": records}, indent=2) + "\n")
print(f"reference multi-key API fixture captured: {args.output}")
