#!/usr/bin/env python3
"""Capture chat SSE stop framing from llama.cpp b13726."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18101")
parser.add_argument("--output", default="test/fixtures/server-chat-stop-stream.json")
args = parser.parse_args()
body = {
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 5, "temperature": 0, "seed": 42,
    "stop": ["7"], "stream": True,
    "stream_options": {"include_usage": True},
}
request = urllib.request.Request(
    args.base_url.rstrip("/") + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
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
    if not chunk.get("choices"):
        events.append({"usage": chunk.get("usage")})
    else:
        choice = chunk["choices"][0]
        events.append({"index": choice["index"],
                       "finish_reason": choice["finish_reason"],
                       "delta": choice["delta"]})
Path(args.output).write_text(json.dumps({"events": events}, indent=2) + "\n")
print(f"captured {len(events)} b13726 chat stop SSE frames: {args.output}")
