#!/usr/bin/env python3
"""Compare Q8_0 encoding with llama.cpp b13726 on both Lisp runtimes."""
import base64
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SEED = 0xA0870
rng = random.Random(SEED)
values = [struct.unpack("<f", struct.pack("<f", rng.uniform(-12, 12)))[0]
          for _ in range(32 * 128)]
raw = struct.pack("<" + "f" * len(values), *values)
with tempfile.TemporaryDirectory(prefix="nl-q8-encode-") as temp:
    helper = Path(temp) / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    expected = subprocess.run([str(helper), "--encode", "8", "4096"],
                              input=raw, stdout=subprocess.PIPE, check=True).stdout
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
             "(require 'base64)",
             f"(let* ((values (nl-llm-ggml-decode 'f32 (base64-decode-string \"{base64.b64encode(raw).decode()}\") 4096)) (i 0)"
             f"(expected (base64-decode-string \"{base64.b64encode(expected).decode()}\")))"]
    forms += ["(let ((actual (nl-llm-ggml-encode 'q8_0 values)) (i 0))",
              "(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) (setq i (1+ i)))",
              f"(unless (= i (length expected)) (princ (format \"seed={SEED} q8_0 encoded byte=%d got=%d want=%d input=%S scale=%S ref-scale=%S\\n\" i (aref actual i) (aref expected i) (aref values (+ (* (/ i 34) 32) (max 0 (- i (* (/ i 34) 34) 2)))) (nl-llm-ggml--ieee-to-float (+ (aref actual (* (/ i 34) 34)) (* 256 (aref actual (1+ (* (/ i 34) 34))))) 5 10 15) (nl-llm-ggml--ieee-to-float (+ (aref expected (* (/ i 34) 34)) (* 256 (aref expected (1+ (* (/ i 34) 34))))) 5 10 15))) (kill-emacs 1)))",
              f"(princ \"Q8_0 ENCODE PASS seed={SEED} values=4096\\n\"))"]
    script = Path(temp) / "encode.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in ([os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
                    [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                     "-Q", "--batch", "-L", str(ROOT / "lisp")]):
        subprocess.run(runtime + ["-l", str(script)], check=True)
