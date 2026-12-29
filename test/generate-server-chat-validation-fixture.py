#!/usr/bin/env python3
"""Capture b13726 validation responses for diverse message JSON shapes."""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-chat-validation.json")
    args = parser.parse_args()
    messages = (None, "text", 7, True, {}, [None], ["text"], [7], [{}],
                [{"role": "user"}], [{"role": "assistant"}],
                [{"role": "user", "content": 7}],
                [{"role": "user", "content": {}}])
    records = []
    for value in messages:
        body_wire = json.dumps({"messages": value}, separators=(",", ":"))
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/apply-template",
            data=body_wire.encode(),
            headers={"Authorization": "Bearer fixture-key",
                     "Content-Type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                status = response.status
                payload = json.loads(response.read())
        except urllib.error.HTTPError as response:
            status = response.code
            payload = json.loads(response.read())
        records.append({"body_wire": body_wire, "status": status, "body": payload})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
