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
    key = {"Authorization": "Bearer fixture-key"}
    cases = (("GET", "/health", {}, None), ("GET", "/v1/health", {}, None),
             ("GET", "/health", {"Authorization": "Bearer incorrect"}, None),
             ("GET", "/props", {}, None), ("GET", "/v1/models", {}, None),
             ("GET", "/props", key, None), ("GET", "/models", key, None),
             ("GET", "/v1/models", key, None),
             ("POST", "/detokenize", {**key, "Content-Type": "application/json"},
              {"tokens": [0, 1, 2, 3]}),
             ("POST", "/tokenize", {**key, "Content-Type": "application/json"},
              {"content": "abc", "add_special": False}),
             ("POST", "/tokenize", {**key, "Content-Type": "application/json"},
              {"content": "abcdefgh", "add_special": False, "with_pieces": True}),
             ("POST", "/tokenize", {**key, "Content-Type": "application/json"},
              {"content": "", "add_special": False}))
    for method, path, headers, request_body in cases:
        data = None if request_body is None else json.dumps(request_body).encode()
        request = urllib.request.Request(args.base_url.rstrip("/") + path,
                                         data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                status = response.status
                payload = json.loads(response.read())
        except urllib.error.HTTPError as response:
            status = response.code
            payload = json.loads(response.read())
        records.append({"method": method, "path": path, "headers": headers,
                        "request": request_body,
                        "status": status, "body": payload})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
