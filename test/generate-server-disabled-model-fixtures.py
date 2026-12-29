#!/usr/bin/env python3
"""Capture disabled embedding and reranking responses from b13726."""
import json
import urllib.error
import urllib.request
from pathlib import Path

CASES = [
    ("/rerank", {"query": "hello", "documents": ["world", "hello"]},
     "server-rerank-disabled.json"),
    ("/v1/embeddings", {"input": "hello"}, "server-embeddings-disabled.json"),
]
for path, body, filename in CASES:
    request = urllib.request.Request(
        "http://127.0.0.1:18082" + path, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status, payload = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, payload = error.code, json.loads(error.read())
    Path("test/fixtures/" + filename).write_text(
        json.dumps({"method": "POST", "path": path, "request": body,
                    "status": status, "body": payload}, indent=2) + "\n")
    print(path, status)
