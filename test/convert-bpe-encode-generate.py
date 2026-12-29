#!/usr/bin/env python3
"""Generate varied GPT-2 BPE cases from b13726 llama-tokenize."""
import json
import random
import re
import subprocess
import sys
from pathlib import Path

MODEL = Path("/tmp/llama-ref/src/models/ggml-vocab-gpt-2.gguf")
TOKENIZE = Path("/tmp/llama-ref/build/bin/llama-tokenize")
hand = [
    "Hello, world!", "I've been told he's there.", "3 33 333 3333 33333 3333333",
    "3.3 3..3 3...3 ------=======", "\n \n\n \n\n\n \t \t\t \t\n",
    "rocket 🚀 with mist 😶‍🌫️ and check ✅", "🦙🦙🦙", "我想在apple工作1314151天～",
    "កាន់តែពិសេសអាច😁", "нещо на Български", "café café", "Straße İstanbul",
    "\r\n\t  ", "punctuation!?...,,;;::---___", "A1B2C3 D4E5F6",
    "'RE you sure? 'M not sure I'll make it, 'D you like tea?", "We'Ve a'lL",
    "<|not-a-real-token|> ordinary text", "tab\there and\nnewlines", "multiple   spaces",
    "‍‌​ and nonbreaking space", "abcdefghijklmnopqrstuvwxyz",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "012345678901234567890123456789",
]
cases = [("hand", text) for text in hand]
atoms = ["word", "Word", "s", "'s", "re", "123", "3.14", "!?", "  ", "\n", "🚀", "😶‍🌫️",
         "🦙", "é", "é", "我", "книга", "ಕನ್ನಡ", "<|x|>", "_", "--", " "]
for seed in range(64):
    rng = random.Random(seed)
    shape = seed % 8
    for _ in range(2):
        count = rng.randrange(2, 12)
        if shape == 0:
            text = " ".join(rng.choice(atoms[:8]) for _ in range(count))
        elif shape == 1:
            text = "".join(rng.choice(atoms[8:]) for _ in range(count))
        elif shape == 2:
            text = rng.choice(["", "\n", "\r\n", "\t", " "]) + " ".join(rng.choice(atoms) for _ in range(count))
        elif shape == 3:
            text = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789.,!?'") for _ in range(count * 4))
        elif shape == 4:
            text = " ".join(rng.choice(["I'll", "we've", "'RE", "'ve", "can't", "they'd"]) for _ in range(count))
        elif shape == 5:
            text = " ".join(rng.choice(["3", "33", "33333", "1.25", "-42", "0000123"]) for _ in range(count))
        elif shape == 6:
            text = " ".join(rng.choice(["我想", "কবিতা", "Български", "é", "é", "🌧️", "🦙"]) for _ in range(count))
        else:
            text = "  ".join(rng.choice(atoms) for _ in range(count))
        cases.append((f"seed-{seed}", text))

output = []
for source, text in cases:
    result = subprocess.run([str(TOKENIZE), "-m", str(MODEL), "--stdin", "--ids", "--no-bos", "--no-escape"],
                            input=text.encode("utf-8"), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, check=True)
    vectors = re.findall(r"\[(.*?)\]", result.stdout.decode("utf-8", "replace"), re.S)
    if not vectors:
        raise RuntimeError(f"b13726 emitted no token IDs for case {source}")
    ids = [int(item) for item in vectors[-1].split(",") if item.strip()]
    output.append({"source": source, "text": text, "ids": ids})
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
print(f"generated {len(output)} GPT-2 BPE cases from b13726 llama-tokenize")
