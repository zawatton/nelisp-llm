#!/usr/bin/env python3
"""Compare Q4_K importance-matrix rows against llama.cpp b13726."""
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
SEEDS = (7851, 657520, 1, 29, 101, 987654321)
SHAPES = (1, 2, 3, 5, 8)  # Q4_K blocks per row

with tempfile.TemporaryDirectory(prefix="nl-q4-imatrix-") as directory:
    tmp = Path(directory)
    helper = tmp / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
        str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
        f"-Wl,-rpath,{LIB}", "-o", str(helper),
    ], check=True)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    case_count = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        for shape in SHAPES:
            count = shape * 256
            values = []
            weights = []
            distribution = case_count % 6
            weight_pattern = (case_count // 2) % 5
            for i in range(count):
                sigma = 10.0 ** rng.uniform(-5, 2)
                if distribution == 0:
                    value = rng.uniform(-8, 8) * sigma
                elif distribution == 1:
                    value = rng.gauss(0, 2) * sigma
                elif distribution == 2:
                    value = rng.uniform(-10, 10) * sigma if rng.randrange(8) == 0 else 0.0
                elif distribution == 3:
                    value = (i % 256 - 128) * sigma / 32
                elif distribution == 4:
                    value = (-1 if (i // 16) & 1 else 1) * sigma
                else:
                    value = rng.choice((-1, 1)) * sigma
                values.append(struct.unpack("<f", struct.pack("<f", value))[0])
                if weight_pattern == 0:
                    weight = 1.0
                elif weight_pattern == 1:
                    weight = 10.0 ** rng.uniform(-2, 2)
                elif weight_pattern == 2:
                    weight = 0.0 if rng.randrange(4) == 0 else rng.uniform(0.1, 3.0)
                elif weight_pattern == 3:
                    weight = 0.01 if i % 32 else 12.0
                else:
                    weight = 0.1 + 2.0 * (i % 256) / 255
                weights.append(struct.unpack("<f", struct.pack("<f", weight))[0])
            input_path = tmp / f"input-{case_count}.f32le"
            weight_path = tmp / f"weights-{case_count}.f32le"
            expected_path = tmp / f"expected-{case_count}.q4k"
            input_path.write_bytes(struct.pack("<" + "f" * count, *values))
            weight_path.write_bytes(struct.pack("<" + "f" * count, *weights))
            combined = input_path.read_bytes() + weight_path.read_bytes()
            expected = subprocess.run(
                [str(helper), "--encode-imatrix", "12", str(count)],
                input=combined, stdout=subprocess.PIPE, check=True).stdout
            expected_path.write_bytes(expected)
            raw_path = str(input_path)
            weights_raw_path = str(weight_path)
            expected_raw_path = str(expected_path)
            forms.append(
                f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(raw_path)}) (buffer-string))) "
                f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(weights_raw_path)}) (buffer-string))) "
                f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(expected_raw_path)}) (buffer-string))) "
                f"(actual (nl-llm-ggml-encode 'q4_K (nl-llm-ggml-decode 'f32 raw {count}) "
                f"(nl-llm-ggml-decode 'f32 wraw {count}))) (i 0)) "
                f"(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
                f"(setq i (1+ i))) "
                f"(unless (= i (length expected)) (error \"seed={seed} blocks={shape} "
                f"distribution={distribution} weights={weight_pattern} block=%d byte=%d "
                f"got=%d want=%d header=%S expected-header=%S scales=%S expected-scales=%S "
                f"payload=%S expected-payload=%S\" "
                f"(/ i 144) i (aref actual i) (aref expected i) "
                f"(substring actual (* (/ i 144) 144) (+ (* (/ i 144) 144) 4)) "
                f"(substring expected (* (/ i 144) 144) (+ (* (/ i 144) 144) 4)) "
                f"(substring actual (+ (* (/ i 144) 144) 4) (+ (* (/ i 144) 144) 16)) "
                f"(substring expected (+ (* (/ i 144) 144) 4) (+ (* (/ i 144) 144) 16)) "
                f"(substring actual (+ (* (/ i 144) 144) 16) (+ (* (/ i 144) 144) 24)) "
                f"(substring expected (+ (* (/ i 144) 144) 16) (+ (* (/ i 144) 144) 24)))))")
            case_count += 1
    forms.append(f'(princ "Q4_K IMATRIX PASS seeds={len(SEEDS)} cases={case_count}\\n")')
    script = tmp / "q2-imatrix.el"
    script.write_text("\n".join(forms) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch", "-L", str(ROOT / "lisp")]),
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
