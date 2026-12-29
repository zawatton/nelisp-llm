#!/usr/bin/env python3
"""Capture b13726's multi-choice text completion SSE structure."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18092")
parser.add_argument("--output", default="test/fixtures/server-completion-stream-n.json")
args = parser.parse_args()
body = {
    "model": "test-model", "prompt": "hello", "stream": True,
    "n": 2, "max_tokens": 1, "logprobs": 1,
    "stream_options": {"include_usage": True},
}
request = urllib.request.Request(
    args.base_url.rstrip("/") + "/v1/completions",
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
    chunk = json.loads(payload)
    choices = chunk.get("choices", [])
    if choices:
        choice = choices[0]
        event = {
            "index": choice["index"],
            "finish_reason": choice["finish_reason"],
            "text_empty": choice["text"] == "",
            "logprobs_null": choice["logprobs"] is None,
        }
        if choice["logprobs"]:
            entry = choice["logprobs"]["content"][0]
            event["entry_keys"] = sorted(entry)
            event["top_entry_keys"] = sorted(entry["top_logprobs"][0])
        events.append(event)
    else:
        usage = chunk.get("usage", {})
        events.append({"usage_keys": sorted(usage),
                       "completion_tokens": usage.get("completion_tokens")})

Path(args.output).write_text(json.dumps({"events": events}, indent=2) + "\n")
print(f"reference completion n stream fixture captured: {args.output}")
