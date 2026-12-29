#!/usr/bin/env python3
"""Capture completion prompt shape results from llama.cpp b13726."""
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
parser.add_argument("--output", default="test/fixtures/server-completion-prompt-shapes.json")
args = parser.parse_args()
port = 18098
server = subprocess.Popen([
    args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
    "-c", "128", "-np", "4",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"
shapes = [
    ("string", "x"),
    ("string_batch", ["x", "y"]),
    ("token_array", [1, 2]),
    ("mixed", ["x", 1]),
    ("token_batch", [[1, 2], [3]]),
    ("prompt_object", {"prompt_string": "xy"}),
    ("multimodal_object", {"prompt_string": "xy", "multimodal_data": [""]}),
    ("empty", []),
    ("empty_object", {}),
    ("number", 3),
    ("invalid_member", ["x", {}]),
]


def post(body):
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, result = error.code, json.loads(error.read())
    if status != 200:
        return {"status": status, "body": result}
    choices = result["choices"]
    return {"status": status, "choice_indices": [item["index"] for item in choices],
            "finish_reasons": [item["finish_reason"] for item in choices],
            "text_empty": [item["text"] == "" for item in choices],
            "usage": {key: result["usage"][key]
                      for key in ("prompt_tokens", "completion_tokens", "total_tokens")}}


def stream(body):
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as response:
        text = response.read().decode()
    events = []
    for frame in text.split("\n\n"):
        if not frame.startswith("data: "):
            continue
        payload = frame[6:]
        if payload == "[DONE]":
            events.append({"done": True})
            continue
        chunk = json.loads(payload)
        if chunk is None:
            continue
        choice = chunk["choices"][0]
        usage = chunk.get("usage", {})
        events.append({"index": choice["index"],
                       "finish_reason": choice["finish_reason"],
                       "text_empty": choice["text"] == "",
                       "usage_keys": sorted(usage),
                       "completion_tokens": usage.get("completion_tokens")})
    return events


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
    for name, prompt in shapes:
        result = post({"prompt": prompt, "n": 2, "max_tokens": 1})
        cases.append({"shape": name, "prompt": prompt, **result})
    stream_events = stream({"prompt": ["x", "y"], "n": 2,
                            "max_tokens": 1, "stream": True})
finally:
    server.terminate()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()

Path(args.output).write_text(json.dumps({"cases": cases,
                                         "stream_events": stream_events}, indent=2) + "\n")
print(f"captured {len(cases)} b13726 prompt shapes and {len(stream_events)} stream events")
