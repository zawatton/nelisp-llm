#!/usr/bin/env python3
"""Capture the b13726 non-streaming Responses envelope."""
import http.client
import json
from pathlib import Path

body = {"input": "hi", "max_output_tokens": 1, "temperature": 0}
connection = http.client.HTTPConnection("127.0.0.1", 18083, timeout=10)
connection.request("POST", "/v1/responses", body=json.dumps(body).encode(),
                   headers={"Authorization": "Bearer fixture-key",
                            "Content-Type": "application/json"})
response = connection.getresponse()
record = {"request": body, "status": response.status,
          "body": json.loads(response.read())}
connection.close()
Path("test/fixtures/server-responses-completion.json").write_text(
    json.dumps(record, separators=(",", ":")) + "\n")
print("reference Responses completion fixture captured")
