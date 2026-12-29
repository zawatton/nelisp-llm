#!/usr/bin/env python3
"""Differential IQ1_M encoder test using shared raw little-endian f32 files."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
lib = llama / "build/bin"
seeds = tuple(map(int, os.environ.get("IQ1M_SEEDS", "11,7851").split(",")))
shapes = tuple(map(int, os.environ.get("IQ1M_SHAPES", "1,2").split(",")))
weight_mode = os.environ.get("IQ1M_WEIGHT_MODE", "random")
modes = tuple(os.environ.get("IQ1M_MODES", "plain,weighted").split(","))

with tempfile.TemporaryDirectory(prefix="nl-iq1-m-reference-") as directory:
    temp = Path(directory)
    helper = temp / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(llama / "src/ggml/include"),
        str(root / "test/quant-reference.c"), "-L", str(lib), "-lggml-base",
        f"-Wl,-rpath,{lib}", "-o", str(helper),
    ], check=True)
    forms = [";;; -*- lexical-binding: t; -*-", "(setq debug-on-error t)",
             "(require 'nl-llm-quantize)"]
    cases = 0
    for seed in seeds:
        rng = random.Random(seed)
        values, weights = [], []
        for shape in shapes:
            for i in range(shape * 256):
                family = cases % 4
                if family == 0:
                    value = rng.gauss(0, 1.5)
                elif family == 1:
                    value = (-1 if i & 1 else 1) * rng.uniform(0.02, 4)
                elif family == 2:
                    value = rng.choice((-2, -1, 0, 1, 2)) * rng.uniform(0.1, 2)
                else:
                    value = rng.uniform(-3, 3) if rng.randrange(6) == 0 else 0.0
                values.append(struct.unpack("<f", struct.pack("<f", value))[0])
                if weight_mode == "ones":
                    weight = 1.0
                elif weight_mode == "zeros":
                    weight = 0.0
                else:
                    weight = 0.0 if rng.randrange(8) == 0 else 10 ** rng.uniform(-2, 2)
                weights.append(struct.unpack("<f", struct.pack("<f", weight))[0])
            cases += 1
        count = len(values)
        raw = struct.pack("<" + "f" * count, *values)
        wraw = struct.pack("<" + "f" * count, *weights)
        input_path, weights_path = temp / f"input-{seed}.f32le", temp / f"weights-{seed}.f32le"
        input_path.write_bytes(raw)
        weights_path.write_bytes(wraw)
        for mode in modes:
            weighted = mode == "weighted"
            expected_path = temp / f"expected-{seed}-{mode}.bin"
            expected = subprocess.run(
                [str(helper), "--encode-imatrix" if weighted else "--encode", "29", str(count)],
                input=raw + (wraw if weighted else b""), stdout=subprocess.PIPE,
                check=True).stdout
            expected_path.write_bytes(expected)
            wexpr = f"(nl-llm-ggml-decode 'f32 wraw {count})" if weighted else "nil"
            forms.append(
                f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string))) "
                f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(weights_path))}) (buffer-string))) "
                f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
                f"(actual (nl-llm-ggml-encode 'iq1_m (nl-llm-ggml-decode 'f32 raw {count}) {wexpr})) "
                f"(i 0)) (while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
                f"(setq i (1+ i))) (unless (= i (length expected)) "
                f"(error \"IQ1_M {mode} seed={seed} block=%d byte=%d got=%d want=%d actual=%S expected=%S\" "
                f"(/ i 56) (% i 56) (aref actual i) (aref expected i) "
                f"(string-to-list (substring actual (* (/ i 56) 56) (* (1+ (/ i 56)) 56))) "
                f"(string-to-list (substring expected (* (/ i 56) 56) (* (1+ (/ i 56)) 56))))))")
    forms.append(f'(princ "IQ1_M PASS cases={cases * 2} seeds={len(seeds)} shapes={len(shapes)}\\n")')
    script = temp / "iq1-m.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
