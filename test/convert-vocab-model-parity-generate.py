#!/usr/bin/env python3
"""Generate varied tokenizer cases from b13726 llama-tokenize vocab models."""
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/tmp/llama-ref/src/models")
TOKENIZE = Path("/tmp/llama-ref/build/bin/llama-tokenize")
MODELS = ["gpt-2", "llama-bpe", "qwen2", "deepseek-coder", "starcoder",
          "falcon", "gemma-4", "command-r", "phi-3"]
nl = chr(10)
hand = ["Hello, world!", "I've been told he's there.", "3 33 333 3333 33333",
        nl + " " + nl + nl + " " + chr(9) + " " + chr(9) + chr(9),
        "rocket 🚀 and rain 🌧️", "café café", "我想在apple工作",
        "нещо на Български", "!?...,,;;::---___", "'RE you sure? 'M not sure",
        "<|not-a-real-token|> ordinary", "tab" + chr(9) + "here" + nl + "newlines"]
atoms = ["word", "Word", "'s", "123", "3.14", "!?", "  ", nl, "🚀", "🌧️",
         "é", "é", "我", "книга", "<|x|>", "--", " "]
cases = []
for model_name in MODELS:
    model = ROOT / f"ggml-vocab-{model_name}.gguf"
    for idx, text in enumerate(hand):
        cases.append((model, f"hand-{idx}", text))
    for seed in range(16):
        rng = random.Random(seed)
        shape = seed % 8
        count = rng.randrange(2, 9)
        if shape == 0:
            text = " ".join(rng.choice(atoms[:6]) for _ in range(count))
        elif shape == 1:
            text = "".join(rng.choice(atoms[6:]) for _ in range(count))
        elif shape == 2:
            text = rng.choice(["", nl, chr(13) + nl, chr(9), " "]) + " ".join(rng.choice(atoms) for _ in range(count))
        elif shape == 3:
            text = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789.,!?'_") for _ in range(count * 3))
        elif shape == 4:
            text = " ".join(rng.choice(["I'll", "we've", "'RE", "'ve", "can't", "they'd"]) for _ in range(count))
        elif shape == 5:
            text = " ".join(rng.choice(["3", "33333", "1.25", "-42", "0000123"]) for _ in range(count))
        elif shape == 6:
            text = " ".join(rng.choice(["我想", "কবিতা", "Български", "é", "é", "🌧️"]) for _ in range(count))
        else:
            text = "  ".join(rng.choice(atoms) for _ in range(count))
        cases.append((model, f"seed-{seed}", text))

output = []
for model, source, text in cases:
    result = subprocess.run([str(TOKENIZE), "-m", str(model), "--stdin", "--ids", "--no-bos", "--no-escape"],
                            input=text.encode("utf-8"), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, check=True)
    vectors = re.findall(r"\[(.*?)\]", result.stdout.decode("utf-8", "replace"), re.S)
    if not vectors:
        raise RuntimeError(f"reference emitted no token IDs for {model.name}:{source}")
    ids = [int(item) for item in vectors[-1].split(",") if item.strip()]
    output.append({"model": str(model), "source": source, "text": text, "ids": ids})
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
print(f"generated {len(output)} cross-model tokenization cases from b13726")
