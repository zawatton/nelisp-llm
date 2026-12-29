#!/usr/bin/env python3
"""Compare the uniform-positive IQ2_XS block with b13726 using shared raw float32."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
lib = llama / "build/bin"
count = 256
raw = struct.pack("<256f", *([1.0] * count))
wraw = struct.pack("<256f", *([1.0] * count))
with tempfile.TemporaryDirectory(prefix="nl-iq2-xs-uniform-") as directory:
    temp = Path(directory)
    helper = temp / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(llama / "src/ggml/include"),
        str(root / "test/quant-reference.c"), "-L", str(lib), "-lggml-base",
        f"-Wl,-rpath,{lib}", "-o", str(helper),
    ], check=True)
    expected = subprocess.run(
        [str(helper), "--encode-imatrix", "17", str(count)],
        input=raw + wraw, stdout=subprocess.PIPE, check=True).stdout
    input_path = temp / "uniform.f32le"
    weights_path = temp / "weights.f32le"
    expected_path = temp / "expected.bin"
    input_path.write_bytes(raw)
    weights_path.write_bytes(wraw)
    expected_path.write_bytes(expected)
    script = temp / "iq2-xs-uniform.el"
    script.write_text("\n".join([
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize)",
        f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string)))",
        f"       (weights (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(weights_path))}) (buffer-string)))",
        f"       (expected (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string)))",
        f"       (actual (nl-llm-ggml-encode 'iq2_xs (nl-llm-ggml-decode 'f32 raw {count}) (nl-llm-ggml-decode 'f32 weights {count}))) (i 0))",
        "  (while (and (< i (length expected)) (= (aref actual i) (aref expected i))) (setq i (1+ i)))",
        "  (unless (= i (length expected)) (error \"IQ2_XS uniform byte=%d got=%d want=%d\" i (aref actual i) (aref expected i))))",
        "(princ \"IQ2_XS uniform reference PASS\\n\")",
    ]) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
