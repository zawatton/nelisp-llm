#!/usr/bin/env python3
"""Capture the CORS preflight response from llama.cpp b13726."""
import urllib.request
from pathlib import Path

request_headers = {"Origin": "http://localhost", "Access-Control-Request-Method": "POST"}
request = urllib.request.Request(
    "http://127.0.0.1:18082/v1/chat/completions", method="OPTIONS", headers=request_headers)
with urllib.request.urlopen(request, timeout=10) as response:
    record = {
        "method": "OPTIONS", "path": "/v1/chat/completions", "headers": request_headers,
        "status": response.status, "body": response.read().decode(),
        "response_headers": {
            "Access-Control-Allow-Origin": response.headers["Access-Control-Allow-Origin"],
            "Access-Control-Allow-Credentials": response.headers["Access-Control-Allow-Credentials"],
            "Access-Control-Allow-Methods": response.headers["Access-Control-Allow-Methods"],
            "Access-Control-Allow-Headers": response.headers["Access-Control-Allow-Headers"],
            "Content-Type": response.headers["Content-Type"],
        },
    }
Path("test/fixtures/server-cors-preflight.json").write_text(__import__("json").dumps(record, indent=2) + "\n")
print("reference CORS preflight fixture captured")
