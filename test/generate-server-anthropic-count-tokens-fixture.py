#!/usr/bin/env python3
"""Capture Anthropic input token counts from a configured b13726 server."""
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18085")
parser.add_argument("--api-key", default="system-fixture")
parser.add_argument("--output", default="test/fixtures/server-anthropic-count-tokens.json")
args = parser.parse_args()
cases = [
    ("without-system", {"messages": [{"role": "user", "content": "Hello"}]}),
    ("system-string", {"system": "You are a helpful assistant.",
                       "messages": [{"role": "user", "content": "Hello"}]}),
    ("system-blocks", {"system": [{"type": "text", "text": "Be concise."},
                                   {"type": "image", "source": {"type": "base64", "data": ""}},
                                   {"type": "text", "text": " Use plain words."}],
                       "messages": [{"role": "user", "content": "Hello"}]}),
    ("billing-header", {"system": "x-anthropic-billing-header: cc_version=2; cch=abcde;Prompt.",
                        "messages": [{"role": "user", "content": "Hello"}]}),
]
records = []
for name, body in cases:
    request = urllib.request.Request(
        args.base_url + "/v1/messages/count_tokens",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": args.api_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, parsed = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, parsed = error.code, json.loads(error.read())
    records.append({"case": name, "request": body, "status": status, "body": parsed})
Path(args.output).write_text(json.dumps({"cases": records}, indent=2) + "\n")
print(f"reference Anthropic count_tokens fixture captured: {args.output}")
