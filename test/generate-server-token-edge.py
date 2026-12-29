#!/usr/bin/env python3
"""Capture hand-picked test-vocabulary tokenizer cases from b13726."""
import json
import urllib.request
from pathlib import Path

TEXTS = [
    "", "a", "A", "0", " ", "\t", "\n", "\r\n", "abc", "abcd", "abcde",
    "abcdef", "abcdefghij", "hello world", "one two three", "<s>", "</s>",
    "<|im_start|>user", "<|im_end|>", "é", "ñ", "漢", "🙂", "e\u0301", "a\0b",
    "quote: \"x\"", "backslash \\", "[1,2,3]", "line1\nline2", "\u00a0",
]


def main():
    records = []
    for index, text in enumerate(TEXTS):
        for with_pieces in (False, True):
            options = {
                "add_special": bool(index & 1),
                "parse_special": bool(index & 2),
                "with_pieces": with_pieces,
            }
            body = {"content": text, **options}
            request = urllib.request.Request(
                "http://127.0.0.1:18082/tokenize", data=json.dumps(body).encode(),
                headers={"Authorization": "Bearer fixture-key", "Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                result = json.loads(response.read())
                records.append({"request": body, "status": response.status, "body": result})
    Path("test/fixtures/server-token-edge.json").write_text(
        json.dumps({"reference": "llama.cpp b13726", "cases": records}, indent=2, ensure_ascii=False) + "\n")
    print("reference tokenizer hand cases=60 with options add_special/parse_special/with_pieces")


if __name__ == "__main__":
    main()
