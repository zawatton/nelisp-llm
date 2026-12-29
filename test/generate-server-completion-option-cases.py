#!/usr/bin/env python3
"""Capture hand-picked b13726 completion option normalization cases."""

import argparse
import http.client
import json
from pathlib import Path
from urllib.parse import urlsplit


OPTIONS = [
    ("seed", 0), ("seed", 123456), ("temperature", 0.0),
    ("temperature", 0.35), ("dynatemp_range", 0.25),
    ("dynatemp_exponent", 1.5), ("top_k", 0), ("top_k", 17),
    ("top_p", 0.5), ("top_p", 1.0), ("min_p", 0.0), ("min_p", 0.2),
    ("top_n_sigma", 2.5), ("xtc_probability", 0.3),
    ("xtc_threshold", 0.4), ("typical_p", 0.65),
    ("repeat_last_n", 0), ("repeat_last_n", 32),
    ("repeat_penalty", 1.2), ("presence_penalty", -0.2),
    ("frequency_penalty", 0.4), ("dry_multiplier", 0.7),
    ("dry_base", 2.1), ("dry_allowed_length", 4),
    ("dry_penalty_last_n", 24), ("dry_sequence_breakers", [";", "!"]),
    ("mirostat", 2), ("mirostat_tau", 6.0), ("mirostat_eta", 0.2),
    ("adaptive_target", 1.25), ("adaptive_decay", 0.75),
    ("stop", ["STOP", "END"]), ("max_tokens", 0), ("n_keep", 3),
    ("n_discard", 2), ("ignore_eos", True), ("stream", False),
    ("logit_bias", {"12": -1.5}), ("n_probs", 3), ("min_keep", 2),
    ("grammar", "root ::= \"x\""), ("grammar_lazy", True),
    ("grammar_triggers", [{"type": 0, "token": 3, "value": "go"}]),
    ("preserved_tokens", ["<x>"]), ("chat_format", "chatml"),
    ("reasoning_format", "none"), ("reasoning_in_content", True),
    ("generation_prompt", "assistant:"),
    ("samplers", ["top_k", "temperature"]),
    ("timings_per_token", True), ("post_sampling_probs", True),
    ("backend_sampling", True), ("lora", ["adapter-a"]),
    ("n_predict", 0), ("n_predict", 1), ("top_k", 1),
    ("top_p", 0.95), ("min_p", 0.05), ("typical_p", 1.0),
    ("repeat_penalty", 1.0), ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0), ("adaptive_decay", 1.0),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18083")
    parser.add_argument("--output", default="test/fixtures/server-completion-option-cases.json")
    args = parser.parse_args()
    base = urlsplit(args.base_url)
    records = []
    for index, (name, value) in enumerate(OPTIONS):
        body = {"prompt": "", "n_predict": 0, name: value}
        connection = http.client.HTTPConnection(base.hostname, base.port or 80, timeout=10)
        connection.request("POST", "/completion", body=json.dumps(body).encode(),
                           headers={"Authorization": "Bearer fixture-key",
                                    "Content-Type": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read())
        records.append({"case": index, "option": name, "value": value,
                        "request": body, "status": response.status, "body": payload})
        connection.close()
    Path(args.output).write_text(json.dumps({"cases": records}, separators=(",", ":")) + "\n")
    print(f"reference completion options captured: {len(records)} cases")


if __name__ == "__main__":
    main()
