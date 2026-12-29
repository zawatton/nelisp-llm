#!/usr/bin/env python3
"""Capture b13726 router model listing, load, and unload responses."""
import argparse
import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True,
                    help="b13726 llama-server executable.")
parser.add_argument("--model", required=True,
                    help="Local GGUF used for the temporary router preset.")
parser.add_argument("--output", default="test/fixtures/server-router-lifecycle.json")
args = parser.parse_args()
port = 18090
name = "test-model"

def request(method, path, body=None):
    headers = {"Authorization": "Bearer fixture-key"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return {"status": response.status, "body": json.loads(response.read())}
    except urllib.error.HTTPError as error:
        return {"status": error.code, "body": json.loads(error.read())}

def status():
    listing = request("GET", "/models")
    entry = next(item for item in listing["body"]["data"] if item["id"] == name)
    return entry["status"]["value"]

with tempfile.NamedTemporaryFile("w", suffix=".ini") as preset:
    preset.write(f"[{name}]\nmodel = {args.model}\nctx-size = 128\n")
    preset.flush()
    server = subprocess.Popen([
        args.server, "--models-preset", preset.name,
        "--host", "127.0.0.1", "--port", str(port), "-c", "128", "-np", "1",
        "--api-key", "fixture-key",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                initial = status()
                break
            except (urllib.error.URLError, StopIteration, KeyError):
                time.sleep(0.1)
        else:
            raise RuntimeError("router server did not become ready")
        load = request("POST", "/models/load", {"model": name})
        deadline = time.monotonic() + 30
        while status() != "loaded" and time.monotonic() < deadline:
            time.sleep(0.05)
        loaded = status()
        already_loaded = request("POST", "/models/load", {"model": name})
        unload = request("POST", "/models/unload?wait=1", {"model": name})
        deadline = time.monotonic() + 30
        while status() != "unloaded" and time.monotonic() < deadline:
            time.sleep(0.05)
        unloaded = status()
        already_unloaded = request("POST", "/models/unload", {"model": name})
        missing_load = request("POST", "/models/load", {"model": "missing"})
        missing_unload = request("POST", "/models/unload", {"model": "missing"})
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()

record = {
    "model": name,
    "initial_status": initial,
    "load": load,
    "loaded_status": loaded,
    "already_loaded": already_loaded,
    "unload": unload,
    "unloaded_status": unloaded,
    "already_unloaded": already_unloaded,
    "missing_load": missing_load,
    "missing_unload": missing_unload,
}
Path(args.output).write_text(json.dumps(record, indent=2) + "\n")
print(f"reference router lifecycle fixture captured: {args.output}")
