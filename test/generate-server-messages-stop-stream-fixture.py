#!/usr/bin/env python3
"""Capture a seeded Anthropic stop-sequence stream from b13726."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18086")
parser.add_argument("--output", default="test/fixtures/server-messages-stop-stream.json")
args = parser.parse_args()
body = {
    "model": "test", "stream": True, "max_tokens": 10,
    "stop_sequences": ["2"], "extra_params": {"seed": 42},
    "messages": [{"role": "user", "content": "hi"}],
}
request = urllib.request.Request(
    args.base_url.rstrip("/") + "/v1/messages",
    data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(request, timeout=30) as response:
    lines = response.read().decode().splitlines()
events = [line[7:] for line in lines if line.startswith("event: ")]
data = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
message_delta = next(item for item in data if item.get("type") == "message_delta")
Path(args.output).write_text(json.dumps({"events": events,
                                         "delta": message_delta["delta"],
                                         "usage": message_delta["usage"]}, indent=2) + "\n")
print(f"reference Anthropic stop stream fixture captured: {args.output}")
