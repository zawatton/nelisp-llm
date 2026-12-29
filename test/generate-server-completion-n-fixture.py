#!/usr/bin/env python3
"""Capture b13726 completion n validation responses."""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-completion-n.json")
    args = parser.parse_args()
    cases = (0, 2, "x")
    records = []
    for n in cases:
        body = {"model": "test-model", "n": n, "prompt": "hi"}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/completions",
            data=json.dumps(body).encode(),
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
        records.append({"request": body, "status": status, "body": payload})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
