#!/usr/bin/env python3
"""Capture b13726 LoRA adapter endpoint cases."""
import http.client
import json
from pathlib import Path

CASES = [("GET", None), ("POST", []),
         ("POST", [{"id": 0, "scale": 0.2}]), ("POST", {"unexpected": True})]
records = []
for index, (method, body) in enumerate(CASES):
    connection = http.client.HTTPConnection("127.0.0.1", 18083, timeout=10)
    raw = None if body is None else json.dumps(body).encode()
    headers = {"Authorization": "Bearer fixture-key"}
    if raw is not None:
        headers["Content-Type"] = "application/json"
    connection.request(method, "/lora-adapters", body=raw, headers=headers)
    response = connection.getresponse()
    records.append({"case": index, "method": method, "path": "/lora-adapters",
                    "request": body, "status": response.status,
                    "body": json.loads(response.read())})
    connection.close()
Path("test/fixtures/server-lora-adapters.json").write_text(
    json.dumps({"cases": records}, separators=(",", ":")) + "\n")
print(f"reference LoRA adapter fixtures captured: {len(records)} cases")
