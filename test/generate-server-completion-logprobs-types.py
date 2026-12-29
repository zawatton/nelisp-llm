#!/usr/bin/env python3
"""Capture /v1/completions logprobs type errors from llama.cpp b13726."""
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
parser.add_argument("--output", default="test/fixtures/server-completion-logprobs-types.json")
args = parser.parse_args()
port = 18094
server = subprocess.Popen([
    args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
    "-c", "128", "-np", "4",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"


def wait_ready():
    for _ in range(100):
        try:
            urllib.request.urlopen(base + "/health", timeout=0.2).close()
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("b13726 server did not start")


def request(value, kind):
    body = {"prompt": "", "n_predict": 0, "logprobs": value}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, result = error.code, json.loads(error.read())
    return {"value": value, "kind": kind, "status": status, "body": result}


try:
    wait_ready()
    cases = [request("words", "string"), request([], "array"),
             request({}, "object")]
finally:
    server.terminate()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()

Path(args.output).write_text(json.dumps({"cases": cases}, indent=2) + "\n")
print(f"captured {len(cases)} b13726 logprobs type errors")
