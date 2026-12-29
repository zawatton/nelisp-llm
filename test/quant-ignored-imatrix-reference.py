#!/usr/bin/env python3
"""Check types whose b13726 quantizer ignores its imatrix argument."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
TYPES = (("f16", 1), ("bf16", 30), ("q1_0", 41), ("q2_0", 42),
         ("q8_0", 8), ("q8_1", 9), ("q8_K", 15), ("f8_e4m3", 43), ("mxfp4", 39),
         ("nvfp4", 40), ("tq1_0", 34), ("tq2_0", 35), ("ptq1_0", 143))
SEEDS = (7851, 657520)
SHAPES = (1, 3, 5)

with tempfile.TemporaryDirectory(prefix="nl-ignored-imatrix-") as directory:
    temp = Path(directory)
    helper = temp / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    cases = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        for blocks in SHAPES:
            count = blocks * 256
            values = []
            weights = []
            for i in range(count):
                family = (i // 256) % 4
                scale = 10.0 ** rng.uniform(-5, 2)
                if family == 0:
                    value = rng.uniform(-12, 12) * scale
                elif family == 1:
                    value = rng.gauss(0, 2) * scale
                elif family == 2:
                    value = rng.uniform(-8, 8) * scale if rng.randrange(8) == 0 else 0.0
                else:
                    value = (i % 256 - 128) * scale / 16
                values.append(struct.unpack("<f", struct.pack("<f", value))[0])
                weight = 0.0 if rng.randrange(5) == 0 else 10 ** rng.uniform(-2, 2)
                weights.append(struct.unpack("<f", struct.pack("<f", weight))[0])
            raw_path = temp / f"input-{seed}-{blocks}.f32le"
            weight_path = temp / f"weights-{seed}-{blocks}.f32le"
            raw_path.write_bytes(struct.pack("<" + "f" * count, *values))
            weight_path.write_bytes(struct.pack("<" + "f" * count, *weights))
            for name, type_id in TYPES:
                expected_path = temp / f"{name}-{seed}-{blocks}.bin"
                expected = subprocess.run(
                    [str(helper), "--encode-imatrix", str(type_id), str(count)],
                    input=raw_path.read_bytes() + weight_path.read_bytes(),
                    stdout=subprocess.PIPE, check=True).stdout
                expected_path.write_bytes(expected)
                forms.append(
                    f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
                    f"(insert-file-contents-literally {json.dumps(str(raw_path))}) (buffer-string))) "
                    f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
                    f"(insert-file-contents-literally {json.dumps(str(weight_path))}) (buffer-string))) "
                    f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
                    f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
                    f"(actual (nl-llm-ggml-encode '{name} (nl-llm-ggml-decode 'f32 raw {count}) "
                    f"(nl-llm-ggml-decode 'f32 wraw {count}))) (i 0)) "
                    f"(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
                    f"(setq i (1+ i))) "
                    f"(unless (= i (length expected)) (error \"{name} seed={seed} blocks={blocks} "
                    f"byte=%d got=%d want=%d\" i (aref actual i) (aref expected i))))")
                cases += 1
    forms.append(f'(princ "ignored imatrix PASS cases={cases} types={len(TYPES)}\\n")')
    script = temp / "ignored-imatrix.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
