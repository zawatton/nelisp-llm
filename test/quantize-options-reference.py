#!/usr/bin/env python3
"""Check quantize type parsing against the b13726 ggml type enumeration."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
with tempfile.TemporaryDirectory(prefix="nl-quant-options-") as directory:
    helper = Path(directory) / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    rows = subprocess.run([str(helper), "--types"], text=True,
                          stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-",
             "(require 'nl-llm-quantize-options)"]
    for row in rows:
        type_id, name, _block, _size = row.split("\t")
        symbol = name.replace("-", "_")
        forms.append(
            f"(unless (eq (nl-llm-quantize-parse-ggml-type \"{name.upper()}\") "
            f"'{symbol}) (error \"type name {name} mismatch\"))")
        forms.append(
            f"(unless (eq (nl-llm-quantize-parse-target-type \"{type_id}\") "
            f"'{symbol}) (error \"type ordinal {type_id} mismatch\"))")
    forms.append(f'(princ "quantize option type parse PASS reference-types={len(rows)}\\n")')
    script = Path(directory) / "options.el"
    script.write_text("\n".join(forms) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"),
                                  "-l", str(script)], check=True)
