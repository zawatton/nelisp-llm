#!/usr/bin/env python3
"""Differentially sample completion prompt shapes from b13726."""
import argparse
import json
import random
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, help="b13726 llama-server executable")
parser.add_argument("--model", required=True, help="Local GGUF used for the fixture")
parser.add_argument("--output", default="test/fixtures/server-completion-prompt-random.json")
args = parser.parse_args()
port = 18099
server = subprocess.Popen([
    args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
    "-c", "128", "-np", "4",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
base = f"http://127.0.0.1:{port}"
seeds = [1, 7, 42, 103, 2025, 4099, 8191, 12037, 65535, 104729, 999983]


def string(rng):
    return rng.choice(["a", "hello", "snowman ☃", "line\nbreak", "q" * rng.randint(1, 9)])


def prompt_shape(rng, kind):
    if kind == "string":
        return string(rng)
    if kind == "string_batch":
        return [string(rng) for _ in range(rng.randint(1, 3))]
    if kind == "token_array":
        return [rng.randrange(8) for _ in range(rng.randint(0, 5))]
    if kind == "mixed":
        return [string(rng), rng.randrange(8), string(rng)]
    if kind == "token_batch":
        return [[rng.randrange(8) for _ in range(rng.randint(1, 4))]
                for _ in range(rng.randint(1, 3))]
    if kind == "prompt_object":
        value = rng.choice([string(rng), [rng.randrange(8) for _ in range(rng.randint(1, 4))],
                            [string(rng), rng.randrange(8)], [string(rng), string(rng)]])
        return {"prompt_string": value}
    if kind == "multimodal":
        return {"prompt_string": string(rng), "multimodal_data": [""]}
    if kind == "invalid":
        return rng.choice([[], {}, 3, 1.5, True, None,
                           {"prompt_string": 3}, ["x", {}], [1.5]])
    raise AssertionError(kind)


def project(prompt, n):
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps({"prompt": prompt, "n": n, "max_tokens": 1}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            status, result = response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        status, result = error.code, json.loads(error.read())
    case = {"prompt_json": json.dumps(prompt, ensure_ascii=False),
            "n": n, "status": status}
    if status != 200:
        case["body"] = result
    else:
        choices = result["choices"]
        case["choice_indices"] = [choice["index"] for choice in choices]
        case["finish_reasons"] = [choice["finish_reason"] for choice in choices]
        case["completion_tokens"] = result["usage"]["completion_tokens"]
    return case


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
    kinds = ["string", "string_batch", "token_array", "mixed", "token_batch",
             "prompt_object", "multimodal", "invalid"]
    for seed in seeds:
        rng = random.Random(seed)
        print(f"seed={seed}")
        for index in range(14):
            kind = kinds[index % len(kinds)]
            prompt = prompt_shape(rng, kind)
            n = rng.randint(1, 2)
            print(f"case seed={seed} shape={kind} prompt={prompt!r}", flush=True)
            case = project(prompt, n)
            case["seed"] = seed
            case["shape"] = kind
            cases.append(case)
finally:
    server.terminate()
    try:
        server.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()

Path(args.output).write_text(json.dumps({"cases": cases}, indent=2) + "\n")
print(f"captured {len(cases)} b13726 completion prompt cases across {len(seeds)} seeds")
