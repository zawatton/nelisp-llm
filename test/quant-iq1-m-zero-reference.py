#!/usr/bin/env python3
"""Compare the exact zero-row IQ1_M encoder case with b13726."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
lib = llama / "build/bin"
with tempfile.TemporaryDirectory(prefix="nl-iq1-m-zero-") as directory:
    temp = Path(directory)
    helper = temp / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(llama / "src/ggml/include"),
        str(root / "test/quant-reference.c"), "-L", str(lib), "-lggml-base",
        f"-Wl,-rpath,{lib}", "-o", str(helper),
    ], check=True)
    values = struct.pack("<256f", *([0.0] * 256))
    weights = struct.pack("<256f", *([1.0] * 256))
    data = temp / "input.f32le"
    wdata = temp / "weights.f32le"
    data.write_bytes(values)
    wdata.write_bytes(weights)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for weighted in (False, True):
        mode = "weighted" if weighted else "plain"
        expected = subprocess.run(
            [str(helper), "--encode-imatrix" if weighted else "--encode", "29", "256"],
            input=values + (weights if weighted else b""), stdout=subprocess.PIPE,
            check=True).stdout
        expected_path = temp / f"expected-{mode}.bin"
        expected_path.write_bytes(expected)
        wexpr = f"(nl-llm-ggml-decode 'f32 wraw 256)" if weighted else "nil"
        forms.append(
            f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(data))}) (buffer-string))) "
            f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(wdata))}) (buffer-string))) "
            f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
            f"(actual (nl-llm-ggml-encode 'iq1_m (nl-llm-ggml-decode 'f32 raw 256) {wexpr}))) "
            f"(unless (string= actual expected) "
            f"(error \"IQ1_M {mode} zero row differs actual=%S expected=%S\" "
            f"(string-to-list actual) (string-to-list expected))))")
    forms.append('(princ "IQ1_M zero-row PASS plain+weighted\\n")')
    script = temp / "iq1-m.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
