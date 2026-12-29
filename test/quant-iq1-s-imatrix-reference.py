#!/usr/bin/env python3
"""Compare weighted IQ1_S against b13726 on shared raw f32 inputs."""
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
seeds = tuple(map(int, os.environ.get(
    "IQ1_SEEDS", "7851,657520,1,29,101,987654321,202404,314159").split(",")))
shapes = tuple(map(int, os.environ.get("IQ1_SHAPES", "1,2,3,5").split(",")))
case_offset = int(os.environ.get("IQ1_CASE_OFFSET", "0"))

with tempfile.TemporaryDirectory(prefix="nl-iq1-s-imatrix-") as directory:
    temp = Path(directory)
    helper = temp / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(llama / "src/ggml/include"),
        str(root / "test/quant-reference.c"), "-L", str(lib), "-lggml-base",
        f"-Wl,-rpath,{lib}", "-o", str(helper),
    ], check=True)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    cases = 0
    for seed in seeds:
        rng = random.Random(seed)
        all_values = []
        all_weights = []
        for shape in shapes:
            count = shape * 256
            family = (case_offset + cases) % 8
            values = []
            weights = []
            for i in range(count):
                scale = 10.0 ** rng.uniform(-5, 2)
                if family == 0:
                    value = 0.0
                elif family == 1:
                    value = scale
                elif family == 2:
                    value = rng.gauss(0, 2) * scale
                elif family == 3:
                    value = rng.uniform(-8, 8) * scale if rng.randrange(8) == 0 else 0.0
                elif family == 4:
                    value = (i % 256 - 128) * scale / 16
                elif family == 5:
                    value = (-1 if i & 1 else 1) * rng.uniform(0.5, 12) * scale
                elif family == 6:
                    value = rng.choice((-3, -2, -1, 0, 1, 2, 3)) * scale
                else:
                    value = rng.uniform(-12, 12) * scale
                values.append(struct.unpack("<f", struct.pack("<f", value))[0])
                weight = (0.0 if rng.randrange(7) == 0 else
                          10 ** rng.uniform(-3, 3))
                weights.append(struct.unpack("<f", struct.pack("<f", weight))[0])
            all_values.extend(values)
            all_weights.extend(weights)
            cases += 1
        count = len(all_values)
        raw = struct.pack("<" + "f" * count, *all_values)
        wraw = struct.pack("<" + "f" * count, *all_weights)
        input_path = temp / f"input-{seed}.f32le"
        weight_path = temp / f"weights-{seed}.f32le"
        expected_path = temp / f"iq1s-{seed}.bin"
        input_path.write_bytes(raw)
        weight_path.write_bytes(wraw)
        expected = subprocess.run(
            [str(helper), "--encode-imatrix", "19", str(count)],
            input=raw + wraw, stdout=subprocess.PIPE, check=True).stdout
        expected_path.write_bytes(expected)
        forms.append(
            f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string))) "
            f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(weight_path))}) (buffer-string))) "
            f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
            f"(actual (nl-llm-ggml-encode 'iq1_s (nl-llm-ggml-decode 'f32 raw {count}) "
            f"(nl-llm-ggml-decode 'f32 wraw {count}))) (i 0)) "
            f"(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
            f"(setq i (1+ i))) "
            f"(unless (= i (length expected)) (error \"IQ1_S seed={seed} "
            f"block=%d byte=%d got=%d want=%d\" (/ i 50) (% i 50) "
            f"(aref actual i) (aref expected i))))")
    forms.append(f'(princ "IQ1_S IMATRIX PASS cases={cases} seeds={len(seeds)} shapes={len(shapes)}\\n")')
    script = temp / "iq1-s-imatrix.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
