#!/usr/bin/env python3
"""Compare unused K/V tensor matching with the exact b13726 helper."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
signature = "static bool tensor_name_match_unused_kv("
start = source.index(signature)
brace = source.index("{", start)
depth = 0
for end in range(brace, len(source)):
    if source[end] == "{":
        depth += 1
    elif source[end] == "}":
        depth -= 1
        if depth == 0:
            helper = source[start:end + 1]
            break
else:
    raise SystemExit("unterminated b13726 unused-KV helper")

names = [
    "blk.0.attn_k.weight", "blk.1.attn_v.weight", "blk.2.attn_q.weight",
    "blk.3.attn_k_norm.weight", "blk.4.attn_v.weight.extra", "blk.5.attn_v.weight",
    "blk.-1.attn_k.weight", "blk.01.attn_k.weight", "blk.6.attn_K.weight",
    "BLK.7.attn_v.weight", "xblk.8.attn_v.weight", "blk.9.attn_k.weightx",
]
rng = random.Random(618105)
for _ in range(600):
    layer = rng.randrange(0, 300)
    name = rng.choice((
        f"blk.{layer}.attn_{rng.choice(('k', 'v'))}.weight",
        f"blk.{layer}.attn_{rng.choice(('q', 'o', 'k_norm'))}.weight",
        f"prefix.blk.{layer}.attn_v.weight",
        f"blk.{layer}.attn_v.weight.extra",
        f"blk.{layer}.attn_{rng.choice(('k', 'v'))}.bias",
    ))
    names.append(name)
cases = [(cutoff, name) for cutoff in (-1, 0, 1, 5, 127, 300) for name in names]

with tempfile.TemporaryDirectory(prefix="nl-quant-unused-kv-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n#include <string>\n#include <regex>\n"
        + helper
        + "\nint main() { int cutoff; std::string name; "
        "while (std::cin >> cutoff >> name) "
        "std::cout << tensor_name_match_unused_kv(name, cutoff) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(f"{cutoff} {name}\n" for cutoff, name in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of unused-KV results")

    def elisp_string(value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    rows = " ".join(
        f"({cutoff} {elisp_string(name)} {int(bool(int(value)))})"
        for (cutoff, name), value in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (unless (eq (nl-llm-quantize-unused-kv-p (nth 1 case) (car case))\n"
        "              (= (nth 2 case) 1))\n"
        "    (error \"unused-KV mismatch: %S\" case)))\n"
        f'(princ "unused K/V PASS cases={len(cases)}\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
