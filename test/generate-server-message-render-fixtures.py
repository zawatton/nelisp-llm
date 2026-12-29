#!/usr/bin/env python3
"""Capture template rendering and token counting responses from b13726."""
import json
import urllib.request
from pathlib import Path

body = {"messages": [{"role": "user", "content": "hi"}]}
cases = []
for path in ("/apply-template", "/v1/messages/count_tokens"):
    request = urllib.request.Request(
        "http://127.0.0.1:18082" + path, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        cases.append({"method": "POST", "path": path, "request": body,
                      "status": response.status, "body": json.loads(response.read())})
Path("test/fixtures/server-message-render.json").write_text(
    json.dumps({"cases": cases}, indent=2) + "\n")
print("reference message rendering and token count captured")
