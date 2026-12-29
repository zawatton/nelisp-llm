#!/usr/bin/env python3
"""Capture varied b13726 message-validation cases for several random seeds."""

import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path


def atom(rng):
    choice = rng.randrange(7)
    return (None, False, rng.randint(-3, 9), rng.random(),
            "text", {}, [])[choice]


def message_value(rng):
    kind = rng.randrange(8)
    if kind < 5:
        return atom(rng)
    role = rng.choice([None, "user", "assistant", "system", 9])
    value = {}
    if role is not None:
        value["role"] = role
    field = rng.choice(["omit", "content", "tool_calls"])
    if field == "content":
        value["content"] = atom(rng)
    elif field == "tool_calls":
        value["tool_calls"] = atom(rng)
    return value


def request_bodies(rng, count):
    values = [None, False, True, 0, 1.25, "s", {}, [], [None], ["s"], [4], [{}],
              [{"role": "user"}], [{"role": "assistant"}],
              [{"role": "user", "content": None}],
              [{"role": "user", "content": 3}],
              [{"role": "user", "content": {}}]]
    for value in values:
        yield {"messages": value}
    for _ in range(count):
        form = rng.randrange(4)
        if form == 0:
            yield {}
        elif form == 1:
            yield {"messages": atom(rng)}
        else:
            yield {"messages": [message_value(rng)
                                for _ in range(rng.randint(0, 4))]}


def capture(base_url, body_wire):
    request = urllib.request.Request(
        base_url.rstrip("/") + "/apply-template",
        data=body_wire.encode(),
        headers={"Authorization": "Bearer fixture-key",
                 "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status = response.status
            payload = json.loads(response.read())
    except urllib.error.HTTPError as response:
        status = response.code
        payload = json.loads(response.read())
    return status, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", default="test/fixtures/server-message-random.json")
    parser.add_argument("--seeds", default="13726,2026,17,91,65537,424242,9001")
    parser.add_argument("--per-seed", type=int, default=48)
    args = parser.parse_args()
    records = []
    for seed_text in args.seeds.split(","):
        seed = int(seed_text)
        rng = random.Random(seed)
        for body in request_bodies(rng, args.per_seed):
            body_wire = json.dumps(body, separators=(",", ":"))
            status, payload = capture(args.base_url, body_wire)
            if status != 200:
                records.append({"seed": seed, "body_wire": body_wire,
                                "status": status, "body": payload})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    print(f"seeds={args.seeds} invalid_cases={len(records)}")


if __name__ == "__main__":
    main()
