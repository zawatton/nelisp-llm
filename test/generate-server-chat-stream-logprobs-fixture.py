#!/usr/bin/env python3
"""Capture b13726's streamed chat logprob field layout."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18086")
parser.add_argument("--output", default="test/fixtures/server-chat-stream-logprobs.json")
args = parser.parse_args()
body = {
    "model": "test-model", "stream": True, "max_tokens": 1,
    "logprobs": True, "top_logprobs": 1,
    "messages": [{"role": "user", "content": "hello"}],
}
request = urllib.request.Request(
    args.base_url.rstrip("/") + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(request, timeout=20) as response:
    lines = response.read().decode().splitlines()

events = []
for line in lines:
    if not line.startswith("data: "):
        continue
    payload = line[6:]
    if payload == "[DONE]":
        events.append({"done": True})
        continue
    choice = json.loads(payload)["choices"][0]
    delta = choice["delta"]
    event = {
        "index": choice["index"],
        "finish_reason": choice["finish_reason"],
        "delta_keys": sorted(delta),
    }
    if "role" in delta:
        event["role"] = delta["role"]
    if choice.get("logprobs"):
        entry = choice["logprobs"]["content"][0]
        event["logprobs_keys"] = sorted(choice["logprobs"])
        event["entry_keys"] = sorted(entry)
        event["top_entry_keys"] = sorted(entry["top_logprobs"][0])
    events.append(event)

Path(args.output).write_text(json.dumps({"events": events}, indent=2) + "\n")
print(f"reference chat logprobs stream fixture captured: {args.output}")
