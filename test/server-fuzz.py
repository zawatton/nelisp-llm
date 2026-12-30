#!/usr/bin/env python3
"""Differentially fuzz b13726 and the Lisp HTTP server.

Usage: python3 test/server-fuzz.py REFERENCE_PORT OUR_PORT SEED REQUEST_COUNT
The summary compares HTTP status for successes and complete JSON bodies for
errors. Every differing request is printed and saved under /tmp/fz-SEED.json.
"""

import collections
import http.client
import json
import random
import sys
import time


RP, OP, SEED, N = map(int, sys.argv[1:5])
R = random.Random(SEED)
VALUES = [None, True, False, 0, 1, -1, 2, 1.5, -0.5, "", "abc", "1", [],
          [1], ["a"], {}, {"a": 1}, 100000, -100000, 1e30, [None], [[1]],
          "\u3042"]
BASE = {
    "/completion": {"prompt": "hello", "n_predict": 1},
    "/v1/completions": {"prompt": "hello", "max_tokens": 1},
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 1},
    "/v1/messages": {"model": "x", "messages": [{"role": "user", "content": "hi"}],
                      "max_tokens": 1},
    "/v1/responses": {"input": "hi", "max_output_tokens": 1},
    "/tokenize": {"content": "hello"},
    "/detokenize": {"tokens": [1, 2]},
    "/apply-template": {"messages": [{"role": "user", "content": "hi"}]},
    "/v1/messages/count_tokens": {"messages": [{"role": "user", "content": "hi"}]},
}
KEYS = ["temperature", "top_k", "top_p", "min_p", "seed", "stop", "stream", "n",
        "logit_bias", "n_probs", "logprobs", "top_logprobs", "grammar", "json_schema",
        "response_format", "tools", "tool_choice", "max_tokens", "n_predict", "samplers",
        "mirostat", "repeat_last_n", "dry_multiplier", "cache_prompt", "id_slot", "messages",
        "prompt", "content", "tokens", "input", "system", "echo", "suffix", "best_of",
        "stream_options", "ignore_eos", "n_keep", "typical_p", "penalty", "lora",
        "return_tokens", "timings_per_token", "reasoning_format", "parallel_tool_calls",
        "add_generation_prompt", "chat_template_kwargs", "top_n", "documents", "query",
        "encoding_format", "dimensions", "model", "with_pieces", "add_special"]


def mutate(path):
    if R.random() < 0.04:
        return R.choice(["", "{", "[]", "null", "1", '"a"', '{"a":}', "{}"]).encode()
    body = json.loads(json.dumps(BASE[path]))
    for _ in range(R.choice([1, 1, 1, 2, 3])):
        chance = R.random()
        if chance < 0.12 and body:
            body.pop(R.choice(list(body)))
        elif chance < 0.3 and isinstance(body.get("messages"), list) and body["messages"]:
            message = body["messages"][0]
            if isinstance(message, dict):
                key = R.choice(["role", "content", "tool_calls", "name", "tool_call_id"])
                message[key] = R.choice(VALUES + ["system", "assistant", "tool", "bogus",
                                                   [{"type": "text"}],
                                                   [{"type": "text", "text": "x"}],
                                                   [{"type": "image_url",
                                                     "image_url": {"url": "x"}}]])
        else:
            body[R.choice(KEYS)] = R.choice(VALUES)
    return json.dumps(body).encode()


def request_once(port, method, path, body):
    try:
        # Model generation in b13726 can take longer than six seconds even for
        # the tiny reference model. Give both sides the same longer window so
        # valid unbounded requests are compared instead of being classified as
        # client-side timeouts.
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        status, raw = response.status, response.read()
        connection.close()
    except Exception as error:  # pylint: disable=broad-exception-caught
        return "X", type(error).__name__
    try:
        return status, json.loads(raw)
    except Exception:  # pylint: disable=broad-exception-caught
        return status, raw[:200].decode("utf8", "replace")


def request(port, method, path, body):
    result = request_once(port, method, path, body)
    if result == ("X", "ConnectionRefusedError"):
        time.sleep(0.6)
        result = request_once(port, method, path, body)
    return result


counts = collections.Counter()
failures = []
for index in range(N):
    path = R.choice(list(BASE))
    method = R.choice(["GET", "PUT", "DELETE"]) if R.random() < 0.03 else "POST"
    body = mutate(path)
    reference = request(RP, method, path, body)
    ours = request(OP, method, path, body)
    ref_error = reference[0] == "X" or reference[0] >= 400
    our_error = ours[0] == "X" or ours[0] >= 400
    if not ref_error and not our_error:
        category = "same"
    elif ref_error and our_error and reference == ours:
        category = "same"
    elif reference[0] == ours[0]:
        category = "status same, text differs"
    else:
        category = f"ref {reference[0]} ours {ours[0]}"
    counts[("err" if ref_error else "ok") + ": " + category] += 1
    if category != "same":
        failures.append((path, method, body.decode("utf8", "replace"), reference, ours))

print(f"seed={SEED} requests={N} summary={dict(counts)} differences={len(failures)}")
output = f"/tmp/fz-{SEED}.json"
with open(output, "w", encoding="utf8") as handle:
    json.dump(failures, handle, ensure_ascii=False)
print(f"difference details: {output}")
