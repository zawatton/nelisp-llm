#!/usr/bin/env python3
"""Capture BERT cases that exercise llama.cpp's single-codepoint NFD map."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    binary, models, output = map(Path, sys.argv[1:4])
    source = Path(__file__).with_name("llm-tokenizer-fixtures.py")
    spec = importlib.util.spec_from_file_location("llm_tokenizer_fixtures", source)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    vocabularies = sorted(models.glob("ggml-vocab-*.gguf"))
    model_index = next(i for i, path in enumerate(vocabularies)
                       if path.name == "ggml-vocab-bert-bge.gguf")
    model = vocabularies[model_index]
    records = []
    for case_index in (14, 22, 38):
        seed = generator.SEEDS[case_index % len(generator.SEEDS)]
        round_index = case_index // len(generator.SEEDS)
        shape = (model_index + case_index) % len(generator.SHAPES)
        rng = generator.random.Random(
            seed ^ ((model_index + 1) * 0x9E3779B1) ^
            (round_index * 0xD1B54A32D192ED03))
        text = generator.SHAPES[shape](rng)
        run = subprocess.run(
            [str(binary), "-m", str(model), "--stdin", "--ids", "--no-bos", "--no-escape"],
            input=text.encode("utf-8"), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, check=True)
        vectors = re.findall(r"\[(.*?)\]", run.stdout.decode("utf-8", "replace"), re.S)
        if not vectors:
            raise RuntimeError("reference emitted no IDs for " + str(case_index))
        ids = [int(x) for x in vectors[-1].split(",") if x.strip()]
        cps = " ".join("#x%x" % ord(c) for c in text)
        records.append('(%s %s (%s) (%s))' %
                       (json.dumps(model.name), json.dumps("random-02-%d" % case_index),
                        cps, " ".join(map(str, ids))))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("(%s)\n" % "\n ".join(records), encoding="utf-8")
    print("NFD cases=%d fixture_bytes=%d" % (len(records), output.stat().st_size))


if __name__ == "__main__":
    main()
