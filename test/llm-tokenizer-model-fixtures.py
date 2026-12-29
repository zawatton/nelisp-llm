#!/usr/bin/env python3
"""Capture the b13726 vocab-only `.inp` suites through llama-tokenize."""
import re
import subprocess
import sys
from pathlib import Path


def main():
    binary, models, output = map(Path, sys.argv[1:4])
    records = []
    for source in sorted(models.glob("ggml-vocab-*.gguf.inp")):
        model = Path(str(source)[:-4])
        sections = source.read_text(encoding="utf-8").split("__ggml_vocab_test__")
        if not sections[-1].strip():
            sections.pop()
        checked_out = source.with_suffix(".out").read_text(encoding="utf-8").splitlines()
        if len(checked_out) != len(sections):
            raise RuntimeError(".inp/.out case count differs for " + model.name)
        for i, raw in enumerate(sections):
            if raw.startswith("\r\n"):
                raw = raw[2:]
            elif raw.startswith("\n"):
                raw = raw[1:]
            prompt = raw[:-1] if raw.endswith("\n") else raw
            if prompt.endswith("\r"):
                prompt = prompt[:-1]
            run = subprocess.run([str(binary), "-m", str(model), "--stdin", "--ids", "--no-bos", "--no-escape"],
                                 input=prompt.encode("utf-8"), stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, check=True)
            vectors = re.findall(r"\[(.*?)\]", run.stdout.decode("utf-8", "replace"), re.S)
            if not vectors:
                raise RuntimeError("reference emitted no IDs for %s case %d" % (model.name, i))
            ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
            checked_ids = [int(x) for x in checked_out[i].split()]
            if ids != checked_ids:
                raise RuntimeError("llama-tokenize disagrees with .out for %s case %d" %
                                   (model.name, i))
            cps = " ".join("#x%x" % ord(c) for c in prompt)
            records.append('("%s" %d (%s) (%s))' %
                           (model.name, i, cps, " ".join(map(str, ids))))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("; generated from b13726 llama-tokenize and vocab .inp suites\n(%s)\n" %
                      "\n ".join(records), encoding="utf-8")
    print("model cases=%d fixture_bytes=%d" % (len(records), output.stat().st_size))


if __name__ == "__main__":
    main()
