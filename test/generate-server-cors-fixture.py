#!/usr/bin/env python3
"""Capture a CORS preflight response from a configured b13726 server."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18082")
parser.add_argument("--origin", default="http://localhost")
parser.add_argument("--origins", default="*")
parser.add_argument("--credentials", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--methods", default="GET, POST, DELETE, OPTIONS")
parser.add_argument("--allow-headers", default="*")
parser.add_argument("--output", default="test/fixtures/server-cors-preflight.json")
args = parser.parse_args()
headers = {"Origin": args.origin, "Access-Control-Request-Method": "POST"}
request = urllib.request.Request(args.base_url + "/v1/chat/completions",
                                 method="OPTIONS", headers=headers)
with urllib.request.urlopen(request, timeout=10) as response:
    record = {
        "method": "OPTIONS", "path": "/v1/chat/completions", "headers": headers,
        "server_options": {"origins": args.origins, "credentials": args.credentials,
                           "methods": args.methods, "allow_headers": args.allow_headers},
        "status": response.status, "body": response.read().decode(),
        "response_headers": {
            "Access-Control-Allow-Origin": response.headers.get("Access-Control-Allow-Origin"),
            "Access-Control-Allow-Credentials": response.headers.get("Access-Control-Allow-Credentials"),
            "Access-Control-Allow-Methods": response.headers.get("Access-Control-Allow-Methods"),
            "Access-Control-Allow-Headers": response.headers.get("Access-Control-Allow-Headers"),
            "Content-Type": response.headers.get("Content-Type"),
        },
    }
Path(args.output).write_text(json.dumps(record, indent=2) + "\n")
print(f"reference CORS fixture captured: {args.output}")
