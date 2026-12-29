#!/usr/bin/env python3
"""Capture `/rerank` validation errors from llama.cpp b13726."""
import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:18103")
parser.add_argument("--output", default="test/fixtures/server-rerank-validation.json")
args = parser.parse_args()
cases = [
    ("missing-query", {"documents": ["d"]}),
    ("query-null", {"query": None, "documents": ["d"]}),
    ("query-number", {"query": 1, "documents": ["d"]}),
    ("query-array", {"query": [], "documents": ["d"]}),
    ("query-video", {"query": {"video": "x"}, "documents": ["d"]}),
    ("query-text-number", {"query": {"text": 1}, "documents": ["d"]}),
    ("query-text-array-item", {"query": {"text": ["a", 1]}, "documents": ["d"]}),
    ("query-image-number", {"query": {"image": 1}, "documents": ["d"]}),
    ("missing-documents", {"query": "q"}),
    ("documents-empty", {"query": "q", "documents": []}),
    ("documents-object", {"query": "q", "documents": {"text": "d"}}),
    ("documents-number-item", {"query": "q", "documents": [1]}),
    ("documents-video", {"query": "q", "documents": [{"video": "x"}]}),
    ("documents-text-number", {"query": "q", "documents": [{"text": 1}]}),
    ("documents-text-array-item", {"query": "q", "documents": [{"text": ["d", 1]}]}),
    ("documents-image-number", {"query": "q", "documents": [{"image": 1}]}),
    ("documents-image-array-item", {"query": "q", "documents": [{"image": [1, "u"]}]}),
    ("negative-top-n", {"query": "q", "documents": ["d"], "top_n": -1}),
    ("top-n-string-fallback", {"query": "q", "documents": ["d1", "d2"], "top_n": "many"}),
    ("top-n-null-fallback", {"query": "q", "documents": ["d1", "d2"], "top_n": None}),
    ("top-n-boolean-fallback", {"query": "q", "documents": ["d1", "d2"], "top_n": True}),
    ("top-n-false", {"query": "q", "documents": ["d1", "d2"], "top_n": False}),
    ("top-n-array-fallback", {"query": "q", "documents": ["d1", "d2"], "top_n": []}),
    ("top-n-object-fallback", {"query": "q", "documents": ["d1", "d2"], "top_n": {}}),
    ("top-n-fractional", {"query": "q", "documents": ["d1", "d2"], "top_n": 1.5}),
    ("top-n-fractional-truncate", {"query": "q", "documents": ["d1", "d2"], "top_n": 2.5}),
    ("top-n-negative-fraction", {"query": "q", "documents": ["d1", "d2"], "top_n": -0.5}),
    ("top-n-int32-max", {"query": "q", "documents": ["d1", "d2"], "top_n": 2147483647}),
    ("top-n-int32-overflow", {"query": "q", "documents": ["d1", "d2"], "top_n": 2147483648}),
    ("top-n-int32-wrap-negative", {"query": "q", "documents": ["d1", "d2"], "top_n": 4294967295}),
    ("top-n-int32-wrap-zero", {"query": "q", "documents": ["d1", "d2"], "top_n": 4294967296}),
    ("top-n-negative-wrap-positive", {"query": "q", "documents": ["d1", "d2"], "top_n": -2147483649}),
    ("top-n-negative-wrap-zero", {"query": "q", "documents": ["d1", "d2"], "top_n": -4294967296}),
    ("top-n-int64-max-wrap-negative", {"query": "q", "documents": ["d1", "d2"], "top_n": 9223372036854775807}),
    ("top-n-uint64-start-wrap-zero", {"query": "q", "documents": ["d1", "d2"], "top_n": 9223372036854775808}),
    ("top-n-uint64-max-wrap-negative", {"query": "q", "documents": ["d1", "d2"], "top_n": 18446744073709551615}),
    ("top-n-uint64-overflow-float", {"query": "q", "documents": ["d1", "d2"], "top_n": 18446744073709551616}),
    ("top-n-int64-min-wrap-zero", {"query": "q", "documents": ["d1", "d2"], "top_n": -9223372036854775808}),
    ("top-n-int64-underflow-float", {"query": "q", "documents": ["d1", "d2"], "top_n": -9223372036854775809}),
    ("top-n-float-int32-overflow", {"query": "q", "documents": ["d1", "d2"], "top_n": 2147483648.0}),
    ("top-n-float-max-truncate", {"query": "q", "documents": ["d1", "d2"], "top_n": 2147483647.9}),
    ("top-n-float-negative-overflow", {"query": "q", "documents": ["d1", "d2"], "top_n": -2147483649.0}),
    ("top-n-float-large", {"query": "q", "documents": ["d1", "d2"], "top_n": 1e20}),
    ("documents-precedes-texts", {"query": "q", "documents": [], "texts": ["d"]}),
    ("null-documents-falls-back-texts", {"query": "q", "documents": None, "texts": ["d"]}),
    ("null-documents-null-texts-empty", {"query": "q", "documents": None, "texts": None}),
    ("null-documents-invalid-texts-item", {"query": "q", "documents": None, "texts": [1]}),
    ("texts-fallback-bad-item", {"query": "q", "texts": [1]}),
    ("raw-base64-invalid", {"query": {"image": "x"}, "documents": ["d"], "top_n": -1}),
    ("raw-base64-valid", {"query": {"image": "YQ=="}, "documents": ["d"], "top_n": -1}),
    ("data-uri-missing-comma", {"query": {"image": "data:image/png;base64"}, "documents": ["d"], "top_n": -1}),
    ("data-uri-invalid-type", {"query": {"image": "data:text/plain;base64,YQ=="}, "documents": ["d"], "top_n": -1}),
    ("data-uri-not-base64", {"query": {"image": "data:image/png,YQ=="}, "documents": ["d"], "top_n": -1}),
    ("data-uri-empty-data", {"query": {"image": "data:image/png;base64,"}, "documents": ["d"], "top_n": -1}),
    ("file-url-without-media-path", {"query": {"image": "file:///tmp/image.png"}, "documents": ["d"], "top_n": -1}),
    ("image-array-media-error", {"query": {"image": ["YQ==", "x"]}, "documents": ["d"], "top_n": -1}),
]
seeds = [3, 17, 29, 42, 81, 127, 313, 512, 1024, 2027, 9001,
         1, 2, 5, 7, 11, 13, 19, 23, 31, 37, 43, 47, 53, 59, 61,
         67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
         131, 137, 139]
print("rerank validation seeds: " + ", ".join(map(str, seeds)))


def random_text_value(rng):
    shape = rng.randrange(5)
    if shape == 0:
        return "text-" + str(rng.randrange(10))
    if shape == 1:
        return ["left", "right"]
    if shape == 2:
        return ["left", 7]
    if shape == 3:
        return rng.choice([None, True, 7.5])
    return {"nested": "value"}


def random_item(rng):
    shape = rng.randrange(7)
    if shape == 0:
        return "document-" + str(rng.randrange(10))
    if shape == 1:
        return rng.choice([None, False, 4, []])
    item = {}
    if shape == 2:
        item["video"] = "v"
    elif shape == 3:
        item["fps"] = 1
    elif shape == 4:
        item["max_frames"] = None
    elif shape == 5:
        item["text"] = random_text_value(rng)
    else:
        item["image"] = rng.choice([None, 4, [1], {}, True])
    if rng.randrange(3) == 0:
        item["text"] = random_text_value(rng)
    return item


for seed in seeds:
    rng = random.Random(seed)
    for index in range(24):
        body = {}
        top_n = rng.choice(["omitted", None, -1, -0.5, 0, 1, 2, 4,
                            1.5, 2.5, True, False, "2", [], {},
                            2147483648, 4294967296, -2147483649,
                            9223372036854775808, 18446744073709551615,
                            18446744073709551616, -9223372036854775809,
                            1e20, -1e20])
        if top_n != "omitted":
            body["top_n"] = top_n
        if rng.randrange(5) != 0:
            body["query"] = random_item(rng)
        key = "documents" if rng.randrange(2) else "texts"
        collection_shape = rng.randrange(4)
        if collection_shape == 0:
            body[key] = [random_item(rng) for _ in range(rng.randrange(0, 4))]
        elif collection_shape == 1:
            body[key] = rng.choice([None, False, "documents", 2.5])
        elif collection_shape == 2:
            body[key] = {"text": random_text_value(rng)}
        else:
            body[key] = []
        if rng.randrange(4) == 0:
            body["documents"] = []
            body["texts"] = ["ignored"]
        cases.append((f"seed-{seed}-case-{index}", body))
    for index in range(5):
        count = rng.randrange(1, 6)
        key = rng.choice(["documents", "texts"])
        query = rng.choice([
            f"query-{seed}-{index}",
            {"text": f"query-{seed}-{index}"},
            {"text": ["query-", str(index)]},
        ])
        documents = []
        for doc_index in range(count):
            text = f"document-{seed}-{index}-{doc_index}"
            documents.append(rng.choice([
                text,
                {"text": text},
                {"text": ["document-", str(doc_index)]},
            ]))
        body = {"query": query, key: documents}
        top_n = rng.choice(["omitted", None, -1, 0, 1, 2, 4, 7,
                            1.5, 2.5, True, False, "2", [], {},
                            2147483648, 4294967296, -2147483649,
                            9223372036854775808, 18446744073709551615,
                            18446744073709551616, -9223372036854775809,
                            1e20, -1e20])
        if top_n != "omitted":
            body["top_n"] = top_n
        cases.append((f"seed-{seed}-valid-{index}", body))

records = []
expected_responses = []
expected_response_ids = {}


def normalized_top_n(body):
    documents = body.get("documents")
    if documents is None:
        documents = body.get("texts")
    if documents is None:
        documents = []
    value = body.get("top_n")
    if value is None:
        return len(documents) if isinstance(documents, list) else 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        if not -9223372036854775808 <= value <= 18446744073709551615:
            return -2147483648
        wrapped = value & 0xffffffff
        return wrapped - 0x100000000 if wrapped >= 0x80000000 else wrapped
    if isinstance(value, float):
        converted = int(value)
        return converted if -2147483648 <= converted <= 2147483647 else -2147483648
    return len(documents) if isinstance(documents, list) else 0


for name, body in cases:
    request = urllib.request.Request(
        args.base_url.rstrip("/") + "/rerank",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            status = response.status
            result = json.loads(response.read())
    except urllib.error.HTTPError as response:
        status = response.code
        result = json.loads(response.read())
    result_count = (len(result.get("results", [])) if isinstance(result, dict)
                    else len(result) if isinstance(result, list) else 0)
    record = {"name": name, "request": body, "status": status,
              "result_count": result_count,
              "normalized_top_n": normalized_top_n(body)}
    if status != 200:
        key = json.dumps(result, sort_keys=True, separators=(",", ":"))
        if key not in expected_response_ids:
            expected_response_ids[key] = len(expected_responses)
            expected_responses.append(result)
        record["expected_id"] = expected_response_ids[key]
    records.append(record)
Path(args.output).write_text(json.dumps({"expected": expected_responses,
                                         "cases": records},
                                        separators=(",", ":")) + "\n")
print(f"captured {len(records)} b13726 rerank validation cases: {args.output}")
