#!/usr/bin/env python3
"""Generate BOS/SEP reference cases using llama.cpp b13726 llama-tokenize."""
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    binary, bert, spm, output = map(Path, sys.argv[1:5])
    cases = [("bert-empty", bert, "", False, False),
             ("bert-hello", bert, "hello", False, False),
             ("bert-no-bos", bert, "hello", True, False),
             ("bert-special", bert, "[CLS] hello [SEP]", True, False),
             ("bert-literal-special", bert, "[CLS] hello [SEP]", True, True),
             ("spm-empty", spm, "", False, False),
             ("spm-hello", spm, "hello", False, False),
             ("spm-special", spm, "<s>hello", True, False)]
    if len(sys.argv) > 5:
        phi3 = Path(sys.argv[5])
        cases.extend([
            ("phi3-rstrip-space", phi3, "<|assistant|>  x", True, False),
            ("phi3-rstrip-tabs", phi3, "<|user|>\t\n x", True, False),
            ("phi3-rstrip-between", phi3, "<|assistant|>  <|user|>  x", True, False),
            ("phi3-rstrip-eos", phi3, "x </s>  y", True, False),
            ("phi3-user-defined-no-parse", phi3, "x</s>  y", True, True),
            ("phi3-keep-unk-space", phi3, "<unk>  x", True, False),
            ("phi3-keep-bos-space", phi3, "<s>  x", True, False),
            ("phi3-keep-eot-space", phi3, "<|endoftext|>  x", True, False),
        ])
    records = []
    for name, model, text, no_bos, no_parse in cases:
        args = [str(binary), "-m", str(model), "--stdin", "--ids", "--no-escape"]
        if no_bos:
            args.append("--no-bos")
        if no_parse:
            args.append("--no-parse-special")
        run = subprocess.run(args, input=text.encode(), stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, check=True)
        vectors = re.findall(r"\[(.*?)\]", run.stdout.decode(), re.S)
        ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
        cps = " ".join("#x%x" % ord(c) for c in text)
        records.append("(%s %s %s (%s) (%s))" % (json.dumps(name),
                       "nil" if no_bos else "t", "nil" if no_parse else "t", cps,
                       " ".join(map(str, ids))))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("; generated from llama-tokenize b13726\n(%s)\n" %
                      "\n ".join(records), encoding="utf-8")
    print("special cases=%d fixture_bytes=%d" % (len(cases), output.stat().st_size))


if __name__ == "__main__":
    main()
