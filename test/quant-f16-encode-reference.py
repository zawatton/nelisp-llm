#!/usr/bin/env python3
"""Compare binary16 encoding with llama.cpp b13726 from_float_ref."""
import os
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SEED = 0xF160
rng = random.Random(SEED)
values = [struct.unpack("<f", struct.pack("<f", rng.uniform(-70000, 70000)))[0]
          for _ in range(1024)]
values[:8] = [0.0, -0.0, 1e-7, -1e-7, 5.960464477539063e-8,
              6.103515625e-5, 65504.0, -65504.0]
raw = struct.pack("<" + "f" * len(values), *values)
with tempfile.TemporaryDirectory(prefix="nl-f16-encode-") as temp:
    input_path = Path(temp) / "input-f32le.bin"
    expected_path = Path(temp) / "expected.bin"
    input_path.write_bytes(raw)
    helper = Path(temp) / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    with input_path.open("rb") as source, expected_path.open("wb") as expected:
        subprocess.run([str(helper), "--encode", "1", str(len(values))],
                       stdin=source, stdout=expected, check=True)
    form = "\n".join([
        ";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
        f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string))) "
        f"(values (nl-llm-ggml-decode 'f32 raw {len(values)})) "
        f"(expected (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
        "(actual (nl-llm-ggml-encode 'f16 values)) (i 0))",
        "(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) (setq i (1+ i)))",
        f"(unless (= i (length expected)) (princ (format \"seed={SEED} f16 byte=%d got=%d want=%d\\n\" i (aref actual i) (aref expected i))) (kill-emacs 1))",
        f"(princ \"F16 ENCODE PASS seed={SEED} values={len(values)}\\n\"))",
    ]) + "\n"
    script = Path(temp) / "f16.el"
    script.write_text(form)
    for runtime in ([os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
                    [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                     "-Q", "--batch", "-L", str(ROOT / "lisp")]):
        subprocess.run(runtime + ["-l", str(script)], check=True)
