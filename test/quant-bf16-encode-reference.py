#!/usr/bin/env python3
"""Compare BF16 encoding with llama.cpp b13726 from_float_ref."""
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
SEED = 0xBF160
rng = random.Random(SEED)
values = [struct.unpack("<f", struct.pack("<f", rng.uniform(-1e30, 1e30)))[0]
          for _ in range(1024)]
raw = struct.pack("<" + "f" * len(values), *values)
with tempfile.TemporaryDirectory(prefix="nl-bf16-encode-") as temp:
    helper = Path(temp) / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    expected = subprocess.run([str(helper), "--encode", "30", str(len(values))],
                              input=raw, stdout=subprocess.PIPE, check=True).stdout
    form = "\n".join([
        ";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
        "(require 'base64)",
        f"(let* ((values (nl-llm-ggml-decode 'f32 (base64-decode-string \"{base64.b64encode(raw).decode()}\") {len(values)})) "
        f"(expected (base64-decode-string \"{base64.b64encode(expected).decode()}\")) "
        "(actual (nl-llm-ggml-encode 'bf16 values)) (i 0))",
        "(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) (setq i (1+ i)))",
        f"(unless (= i (length expected)) (princ (format \"seed={SEED} bf16 byte=%d got=%d want=%d\\n\" i (aref actual i) (aref expected i))) (kill-emacs 1))",
        f"(princ \"BF16 ENCODE PASS seed={SEED} values={len(values)}\\n\"))",
    ]) + "\n"
    script = Path(temp) / "bf16.el"
    script.write_text(form)
    for runtime in ([os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
                    [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                     "-Q", "--batch", "-L", str(ROOT / "lisp")]):
        subprocess.run(runtime + ["-l", str(script)], check=True)
