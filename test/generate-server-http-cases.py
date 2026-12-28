#!/usr/bin/env python3
"""Capture selected HTTP header and health-route cases from llama-server."""

import argparse
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-http-cases.json")
    args = parser.parse_args()
    base = urlsplit(args.base_url)
    paths = ("/health", "/v1/health", "/health?check=1", "/v1/health?check=1",
             "/health?model=test", "/v1/health?model=test", "/health?empty=",
             "/v1/health?empty=", "/health?path=%2F", "/v1/health?path=%2F")
    header_sets = (
        {},
        {"Accept": "application/json"},
        {"Accept": "*/*"},
        {"User-Agent": "llm-server-case"},
        {"Origin": "http://localhost"},
        {"Authorization": "Bearer incorrect"},
        {"Connection": "close"},
        {"Host": "test.invalid"},
    )
    records = []
    for path_index, path in enumerate(paths):
        for header_index, headers in enumerate(header_sets):
            connection = http.client.HTTPConnection(base.hostname, base.port or 80, timeout=5)
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            payload = json.loads(response.read())
            records.append({"case": f"path-{path_index:02d}-headers-{header_index:02d}",
                            "method": "GET", "path": path, "headers": headers,
                            "status": response.status, "body": payload})
            connection.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
