#!/usr/bin/env python3
"""Generate WordPiece cases from b13726's vocab-only reference inputs."""
import re
import subprocess
import sys
from pathlib import Path


def main():
    binary, model, source, output = map(Path, sys.argv[1:5])
    text = source.read_text(encoding="utf-8")
    sections = text.split("__ggml_vocab_test__")[:-1]
    records = []
    for i, raw in enumerate(sections):
        if raw.startswith("\r\n"):
            raw = raw[2:]
        elif raw.startswith("\n"):
            raw = raw[1:]
        prompt = raw[:-1] if raw.endswith("\n") else raw
        if prompt.endswith("\r"):
            prompt = prompt[:-1]
        run = subprocess.run([str(binary), "-m", str(model), "--stdin",
                              "--ids", "--no-bos", "--no-escape"], input=prompt.encode("utf-8"),
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             check=True)
        vectors = re.findall(r"\[(.*?)\]", run.stdout.decode("utf-8", "replace"), re.S)
        if not vectors:
            raise RuntimeError("reference emitted no IDs for WPM case %d" % i)
        ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
        codepoints = " ".join("#x%x" % ord(c) for c in prompt)
        records.append('("bert-%02d" (%s) (%s))' %
                       (i, codepoints, " ".join(map(str, ids))))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("; generated from llama.cpp b13726 llama-tokenize\n(%s)\n" %
                      "\n ".join(records), encoding="utf-8")
    print("WPM reference fixture: %d cases, %d bytes" %
          (len(records), output.stat().st_size))


if __name__ == "__main__":
    main()
