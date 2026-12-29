#!/usr/bin/env python3
"""Compare weighted and unweighted IQ2_S against b13726 raw f32 rows."""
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
    "IQ2S_SEEDS", "7851,657520,1,29,101,987654321").split(",")))
shapes = tuple(map(int, os.environ.get("IQ2S_SHAPES", "1,2,3,5").split(",")))
case_offset = int(os.environ.get("IQ2S_CASE_OFFSET", "0"))

with tempfile.TemporaryDirectory(prefix="nl-iq2-s-reference-") as directory:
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
                weight = 0.0 if rng.randrange(7) == 0 else 10 ** rng.uniform(-3, 3)
                weights.append(struct.unpack("<f", struct.pack("<f", weight))[0])
            all_values.extend(values)
            all_weights.extend(weights)
            cases += 1
        count = len(all_values)
        raw = struct.pack("<" + "f" * count, *all_values)
        wraw = struct.pack("<" + "f" * count, *all_weights)
        input_path = temp / f"input-{seed}.f32le"
        weights_path = temp / f"weights-{seed}.f32le"
        input_path.write_bytes(raw)
        weights_path.write_bytes(wraw)
        for weighted, mode in ((False, "plain"), (True, "weighted")):
            expected_path = temp / f"expected-{seed}-{mode}.bin"
            command = [str(helper), "--encode-imatrix" if weighted else "--encode",
                       "22", str(count)]
            expected = subprocess.run(
                command, input=raw + (wraw if weighted else b""),
                stdout=subprocess.PIPE, check=True).stdout
            expected_path.write_bytes(expected)
            weights_expr = (f"(nl-llm-ggml-decode 'f32 wraw {count})" if weighted else "nil")
            forms.append(
                f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string))) "
                f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(weights_path))}) (buffer-string))) "
                f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
                f"(actual (nl-llm-ggml-encode 'iq2_s (nl-llm-ggml-decode 'f32 raw {count}) "
                f"{weights_expr})) (i 0)) "
                f"(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
                f"(setq i (1+ i))) "
                f"(unless (= i (length expected)) "
                f"(let* ((start (* (/ i 82) 82)) (end (+ start 82))) "
                f"(error \"IQ2_S {mode} seed={seed} block=%d byte=%d got=%d want=%d "
                f"actual-block=%S expected-block=%S\" (/ i 82) (% i 82) "
                f"(aref actual i) (aref expected i) "
                f"(string-to-list (substring actual start end)) "
                f"(string-to-list (substring expected start end))))))")
    forms.append(f'(princ "IQ2_S PASS cases={cases * 2} seeds={len(seeds)} shapes={len(shapes)}\\n")')
    script = temp / "iq2-s.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
