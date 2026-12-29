#!/usr/bin/env python3
"""Capture b13726 detokenize behavior across JSON token array shapes."""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-detokenize-shapes.json")
    args = parser.parse_args()
    bodies = ({}, {"tokens": None}, {"tokens": False}, {"tokens": True},
              {"tokens": 3}, {"tokens": 1.2}, {"tokens": "text"},
              {"tokens": {}}, {"tokens": []}, {"tokens": [None]},
              {"tokens": [False]}, {"tokens": [True]}, {"tokens": [1.2]},
              {"tokens": ["1"]}, {"tokens": [{}]}, {"tokens": [-1]},
              {"tokens": [999]})
    records = []
    for body in bodies:
        body_wire = json.dumps(body, separators=(",", ":"))
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/detokenize",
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
