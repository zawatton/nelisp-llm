#!/usr/bin/env python3
"""Capture fractional chat top_logprobs counts from llama.cpp b13726."""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, help="b13726 llama-server executable")
parser.add_argument("--model", required=True, help="Local GGUF used for the fixture")
parser.add_argument("--output", default="test/fixtures/server-chat-top-logprobs-counts.json")
args = parser.parse_args()
port = 18101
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
    for stream in [False, True]:
        for requested in [1.5, 2.9]:
            body = {"messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 1, "logprobs": True,
                    "top_logprobs": requested, "stream": stream}
            req = urllib.request.Request(
                base + "/v1/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=8) as response:
                raw = response.read().decode()
            if stream:
                counts = []
                for frame in raw.split("\n\n"):
                    if not frame.startswith("data: {"):
                        continue
                    choice = json.loads(frame[6:])["choices"][0]
                    content = (choice.get("logprobs") or {}).get("content") or []
                    if content:
                        counts.append(len(content[0]["top_logprobs"]))
            else:
                choice = json.loads(raw)["choices"][0]
                counts = [len(item["top_logprobs"])
                          for item in choice["logprobs"]["content"]]
            cases.append({"stream": stream, "requested": requested,
                          "status": response.status, "top_counts": counts})
finally:
    server.terminate()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()

Path(args.output).write_text(json.dumps({"cases": cases}, indent=2) + "\n")
print(f"captured {len(cases)} b13726 chat top_logprobs cases")
