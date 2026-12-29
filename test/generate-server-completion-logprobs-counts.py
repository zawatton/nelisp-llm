#!/usr/bin/env python3
"""Capture fractional completion logprobs counts from llama.cpp b13726."""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, help="b13726 llama-server executable")
parser.add_argument("--model", required=True, help="Local GGUF used for the fixture")
parser.add_argument("--output", default="test/fixtures/server-completion-logprobs-counts.json")
args = parser.parse_args()
port = 18095
server = subprocess.Popen([
    args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
    "-c", "128", "-np", "4",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"

try:
    for _ in range(100):
        try:
            urllib.request.urlopen(base + "/health", timeout=0.2).close()
            break
        except Exception:
            time.sleep(0.1)
    else:
        raise RuntimeError("b13726 server did not start")
    cases = []
    for requested in [1.5, 2.9]:
        req = urllib.request.Request(
            base + "/v1/completions",
            data=json.dumps({"prompt": "x", "n_predict": 1,
                             "logprobs": requested}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as response:
            result = json.loads(response.read())
        entries = result["choices"][0]["logprobs"]["content"]
        cases.append({"requested": requested, "status": response.status,
                      "top_counts": [len(entry["top_logprobs"]) for entry in entries]})
finally:
    server.terminate()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()

Path(args.output).write_text(json.dumps({"cases": cases}, indent=2) + "\n")
print(f"captured {len(cases)} b13726 fractional logprobs cases")
