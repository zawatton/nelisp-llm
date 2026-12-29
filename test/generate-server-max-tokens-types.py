#!/usr/bin/env python3
"""Capture OpenAI max_tokens type errors from llama.cpp b13726."""
import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, help="b13726 llama-server executable")
parser.add_argument("--model", required=True, help="Local GGUF used for the fixture")
parser.add_argument("--output", default="test/fixtures/server-max-tokens-types.json")
args = parser.parse_args()
port = 18097
server = subprocess.Popen([
    args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
    "-c", "128", "-np", "4",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"


def request(path, value, kind):
    body = {"prompt": "x", "max_tokens": value}
    if path == "/v1/chat/completions":
        body = {"messages": [{"role": "user", "content": "x"}],
                "max_tokens": value}
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, result = error.code, json.loads(error.read())
    return {"path": path, "value": value, "kind": kind,
            "status": status, "body": result}


try:
    for _ in range(100):
        try:
            urllib.request.urlopen(base + "/health", timeout=0.2).close()
            break
        except Exception:
            time.sleep(0.1)
    else:
        raise RuntimeError("b13726 server did not start")
    cases = [request(path, value, kind)
             for path in ["/v1/completions", "/v1/chat/completions"]
             for value, kind in [("words", "string"), ([], "array"), ({}, "object")]]
finally:
    server.terminate()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()

Path(args.output).write_text(json.dumps({"cases": cases}, indent=2) + "\n")
print(f"captured {len(cases)} b13726 max_tokens type errors")
