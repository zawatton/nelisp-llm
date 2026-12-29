#!/usr/bin/env python3
"""Capture the enabled /metrics response from llama.cpp b13726."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18083")
parser.add_argument("--output", default="test/fixtures/server-metrics-enabled.json")
args = parser.parse_args()
with urllib.request.urlopen(args.base_url + "/metrics", timeout=10) as response:
    record = {
        "status": response.status,
        "body": response.read().decode(),
        "content_type": response.headers.get("Content-Type"),
        "has_start_header": response.headers.get("Process-Start-Time-Unix") is not None,
    }
Path(args.output).write_text(json.dumps(record, separators=(",", ":")) + "\n")
print(f"reference metrics fixture captured: {args.output}")
