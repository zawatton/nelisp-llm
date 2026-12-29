#!/usr/bin/env python3
"""Capture the b13726 no-idle-slot error while a stream is decoding."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18086")
parser.add_argument("--output", default="test/fixtures/server-slots-no-slot.json")
args = parser.parse_args()
base = args.base_url.rstrip("/")
headers = {"Authorization": "Bearer fixture-key"}
body = {
    "model": "test-model", "stream": True, "max_tokens": 4096,
    "ignore_eos": True,
    "messages": [{"role": "user", "content": "hello"}],
}
request = urllib.request.Request(
    base + "/v1/chat/completions", data=json.dumps(body).encode(),
    headers={**headers, "Content-Type": "application/json"}, method="POST",
)
with urllib.request.urlopen(request, timeout=20) as stream:
    stream.readline()
    slots_request = urllib.request.Request(
        base + "/slots?fail_on_no_slot=true", headers=headers)
    try:
        with urllib.request.urlopen(slots_request, timeout=10) as response:
            record = {"method": "GET", "path": "/slots?fail_on_no_slot=true",
                      "status": response.status,
                      "body": json.loads(response.read())}
    except Exception as error:
        if not hasattr(error, "code"):
            raise
        record = {"method": "GET", "path": "/slots?fail_on_no_slot=true",
                  "status": error.code, "body": json.loads(error.read())}
    stream.close()

Path(args.output).write_text(json.dumps(record, indent=2) + "\n")
print(f"reference no-idle-slot fixture captured: {args.output}")
