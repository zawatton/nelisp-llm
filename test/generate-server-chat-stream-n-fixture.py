#!/usr/bin/env python3
"""Capture b13726's streamed chat `n` and per-choice usage framing."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18088")
parser.add_argument("--output", default="test/fixtures/server-chat-stream-n.json")
args = parser.parse_args()
body = {
    "model": "test-model", "stream": True, "n": 2, "max_tokens": 1,
    "stream_options": {"include_usage": True},
    "messages": [{"role": "user", "content": "hello"}],
}
request = urllib.request.Request(
    args.base_url.rstrip("/") + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(request, timeout=30) as response:
    lines = response.read().decode().splitlines()

events = []
for line in lines:
    if not line.startswith("data: "):
        continue
    payload = line[6:]
    if payload == "[DONE]":
        events.append({"done": True})
        continue
    chunk = json.loads(payload)
    choices = chunk.get("choices", [])
    if not choices:
        events.append({"usage": chunk["usage"]})
        continue
    choice = choices[0]
    delta = choice["delta"]
    event = {
        "index": choice["index"],
        "finish_reason": choice["finish_reason"],
        "delta_keys": sorted(delta),
    }
    if "role" in delta:
        event["role"] = delta["role"]
    events.append(event)

Path(args.output).write_text(json.dumps({"events": events}, indent=2) + "\n")
print(f"reference chat n stream fixture captured: {args.output}")
