#!/usr/bin/env python3
"""Capture the b13726 Anthropic Messages SSE event sequence."""

import argparse
import json
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-messages-sse.json")
    args = parser.parse_args()
    body = {"model": "test-model", "stream": True, "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}]}
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/messages",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        lines = response.read().decode().splitlines()
    events = [line[7:] for line in lines if line.startswith("event: ")]
    start_data = next(json.loads(line[6:]) for line in lines
                      if line.startswith("data: ")
                      and json.loads(line[6:]).get("type") == "message_start")
    start_message = start_data["message"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"events": events,
                                  "start_stop_reason": start_message["stop_reason"],
                                  "start_stop_sequence": start_message["stop_sequence"]},
                                 indent=2) + "\n")


if __name__ == "__main__":
    main()
