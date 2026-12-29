#!/usr/bin/env python3
"""Capture the b13726 response to a malformed HTTP request line."""
import json
import socket
from pathlib import Path

with socket.create_connection(("127.0.0.1", 18082), timeout=10) as client:
    client.sendall(b"BROKEN\r\n\r\n")
    chunks = []
    while True:
        chunk = client.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
response = b"".join(chunks)
head, body = response.split(b"\r\n\r\n", 1)
lines = head.decode("ascii").split("\r\n")
status = int(lines[0].split()[1])
headers = {name: value.strip() for name, value in
           (line.split(":", 1) for line in lines[1:])}
fixture = {"request": "BROKEN", "status": status, "headers": headers,
           "body": body.decode("utf-8")}
Path("test/fixtures/server-malformed-http.json").write_text(
    json.dumps(fixture, indent=2) + "\n")
print("captured malformed request response from b13726")
