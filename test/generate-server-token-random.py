#!/usr/bin/env python3
"""Generate seeded tokenizer responses from a running b13726 server."""

import argparse
import http.client
import json
import random
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--seed", type=int, default=13726)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--output", default="test/fixtures/server-token-random.json")
    args = parser.parse_args()
    print(f"reference tokenizer seed={args.seed} cases={args.count}")
    rng = random.Random(args.seed)
    base = urlsplit(args.base_url)
    alphabet = "abcXYZ09 .,!?:;_-/\né🙂"
    records = []
    for index in range(args.count):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 33)))
        request_body = {"content": text, "add_special": bool(index % 2),
                        "with_pieces": bool((index // 2) % 2)}
        connection = http.client.HTTPConnection(base.hostname, base.port or 80, timeout=5)
        connection.request("POST", "/tokenize", body=json.dumps(request_body).encode(),
                           headers={"Authorization": "Bearer fixture-key",
                                    "Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read())
        records.append({"case": index, "method": "POST", "path": "/tokenize",
                        "request": request_body, "status": response.status,
                        "body": payload})
        connection.close()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"seed": args.seed, "cases": records},
                                 ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
