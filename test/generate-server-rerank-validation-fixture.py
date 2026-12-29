#!/usr/bin/env python3
"""Capture `/rerank` validation errors from llama.cpp b13726."""
import argparse
import json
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
    ("documents-precedes-texts", {"query": "q", "documents": [], "texts": ["d"]}),
    ("texts-fallback-bad-item", {"query": "q", "texts": [1]}),
]
records = []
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
    records.append({"name": name, "request": body,
                    "status": status, "expected": result})
Path(args.output).write_text(json.dumps({"cases": records}, indent=2) + "\n")
print(f"captured {len(records)} b13726 rerank validation cases: {args.output}")
