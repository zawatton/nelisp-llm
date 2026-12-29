#!/usr/bin/env python3
"""Capture varied zero-token completion option combinations from b13726."""

import argparse
import http.client
import json
import random
from pathlib import Path
from urllib.parse import urlsplit


VALUES = {
    "seed": [0, 1, 13726, 4294967295],
    "temperature": [0.0, 0.25, 0.8, 1.2],
    "dynatemp_range": [0.0, 0.15, 0.5],
    "dynatemp_exponent": [0.5, 1.0, 1.5],
    "top_k": [0, 1, 7],
    "top_p": [0.1, 0.5, 0.95, 1.0],
    "min_p": [0.0, 0.05, 0.2],
    "top_n_sigma": [-1.0, 0.5, 2.0],
    "xtc_probability": [0.0, 0.2, 0.8],
    "xtc_threshold": [0.1, 0.3, 0.75],
    "typical_p": [0.2, 0.7, 1.0],
    "repeat_last_n": [0, 16, 64],
    "repeat_penalty": [0.8, 1.0, 1.25],
    "presence_penalty": [-0.5, 0.0, 0.3],
    "frequency_penalty": [-0.25, 0.0, 0.5],
    "dry_multiplier": [0.0, 0.3, 1.0],
    "dry_base": [1.25, 1.75, 2.0],
    "dry_allowed_length": [1, 2, 4],
    "dry_penalty_last_n": [0, 32, 64],
    "dry_sequence_breakers": [["\n"], [";", "END"]],
    "mirostat": [0, 1, 2],
    "mirostat_tau": [3.0, 5.0, 8.0],
    "mirostat_eta": [0.05, 0.1, 0.2],
    "adaptive_target": [-1.0, 0.2, 0.75, 1.0],
    "adaptive_decay": [0.1, 0.5, 0.9, 0.99],
    "stop": [[], ["END"], ["STOP", "DONE"]],
    "n_keep": [0, 1, 8],
    "n_discard": [0, 2, 10],
    "ignore_eos": [False, True],
    "stream": [False],
    "logit_bias": [{}, {"12": -1.5}],
    "n_probs": [0, 1, 5],
    "min_keep": [0, 1, 4],
    "grammar": [""],
    "grammar_lazy": [False],
    "grammar_triggers": [[]],
    "preserved_tokens": [[], ["<x>"]],
    "chat_format": ["chatml", "Content-only"],
    "reasoning_format": ["none", "deepseek"],
    "reasoning_in_content": [False, True],
    "generation_prompt": ["", "assistant:"],
    "samplers": [["top_k"], ["temperature", "top_p"]],
    "timings_per_token": [False, True],
    "post_sampling_probs": [False, True],
    "backend_sampling": [False],
    "lora": [[], ["adapter-a"]],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18083")
    parser.add_argument("--seeds", default="13726,2026,17,91,65537,424242,9001")
    parser.add_argument("--per-seed", type=int, default=80)
    parser.add_argument("--output-dir", default="test/fixtures")
    args = parser.parse_args()
    base = urlsplit(args.base_url)
    for seed_text in args.seeds.split(","):
        seed = int(seed_text)
        rng = random.Random(seed)
        records = []
        for index in range(args.per_seed):
            body = {"prompt": rng.choice(["", "a", "hello world", "🙂 punctuation: !?"]),
                    "n_predict": 0}
            names = rng.sample(list(VALUES), rng.randint(1, 7))
            for name in names:
                body[name] = rng.choice(VALUES[name])
            connection = http.client.HTTPConnection(base.hostname, base.port or 80, timeout=10)
            try:
                connection.request("POST", "/completion", body=json.dumps(body).encode(),
                                   headers={"Authorization": "Bearer fixture-key",
                                            "Content-Type": "application/json"})
                response = connection.getresponse()
            except OSError as error:
                raise RuntimeError(
                    f"reference connection failed seed={seed} case={index} "
                    f"request={body!r}") from error
            raw = response.read()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                raise RuntimeError(
                    f"non-JSON reference response seed={seed} case={index} "
                    f"status={response.status} body={raw[:200]!r} request={body!r}")
            records.append({"case": index, "request": body, "status": response.status,
                            "body": payload})
            connection.close()
        path = Path(args.output_dir) / f"server-completion-options-random-{seed}.json"
        path.write_text(json.dumps({"seed": seed, "cases": records},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"reference completion seed={seed} cases={len(records)} file={path}")


if __name__ == "__main__":
    main()
