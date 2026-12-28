#!/usr/bin/env python3
"""Capture small JSON fixtures from a running llama.cpp b13726 server."""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-basic.json")
    args = parser.parse_args()
    records = []
    cases = (("/health", {}), ("/v1/health", {}),
             ("/health", {"Authorization": "Bearer incorrect"}),
             ("/props", {}), ("/v1/models", {}),
             ("/props", {"Authorization": "Bearer fixture-key"}),
             ("/models", {"Authorization": "Bearer fixture-key"}),
             ("/v1/models", {"Authorization": "Bearer fixture-key"}))
    for path, headers in cases:
        request = urllib.request.Request(args.base_url.rstrip("/") + path,
                                         headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                status = response.status
                payload = json.loads(response.read())
        except urllib.error.HTTPError as response:
            status = response.code
            payload = json.loads(response.read())
        records.append({"method": "GET", "path": path, "headers": headers,
                        "status": status, "body": payload})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
