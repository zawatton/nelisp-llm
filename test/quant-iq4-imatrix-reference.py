#!/usr/bin/env python3
"""Compare weighted IQ4_NL and IQ4_XS against b13726 on shared raw f32."""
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
types = (("iq4_nl", 20, 18), ("iq4_xs", 23, 136))
seeds = (7851, 657520, 1, 29, 101, 987654321)
shapes = (1, 2, 3, 5)
with tempfile.TemporaryDirectory(prefix="nl-iq4-imatrix-") as directory:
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
        for shape in shapes:
            count = shape * 256
            family = cases % 6
            values = []
            weights = []
            for i in range(count):
                scale = 10.0 ** rng.uniform(-5, 2)
                if family == 0:
                    value = rng.uniform(-12, 12) * scale
                elif family == 1:
                    value = rng.gauss(0, 2) * scale
                elif family == 2:
                    value = rng.uniform(-8, 8) * scale if rng.randrange(8) == 0 else 0.0
                elif family == 3:
                    value = (i % 256 - 128) * scale / 16
                elif family == 4:
                    value = (-1 if i & 1 else 1) * rng.uniform(0.5, 12) * scale
                else:
                    value = rng.choice((-1, 1)) * scale
                values.append(struct.unpack("<f", struct.pack("<f", value))[0])
                weight = 0.0 if rng.randrange(5) == 0 else 10 ** rng.uniform(-2, 2)
                weights.append(struct.unpack("<f", struct.pack("<f", weight))[0])
            raw = struct.pack("<" + "f" * count, *values)
            wraw = struct.pack("<" + "f" * count, *weights)
            input_path = temp / f"input-{seed}-{shape}.f32le"
            weight_path = temp / f"weights-{seed}-{shape}.f32le"
            input_path.write_bytes(raw)
            weight_path.write_bytes(wraw)
            for name, type_id, block_bytes in types:
                expected_path = temp / f"{name}-{seed}-{shape}.bin"
                expected = subprocess.run(
                    [str(helper), "--encode-imatrix", str(type_id), str(count)],
                    input=raw + wraw, stdout=subprocess.PIPE, check=True).stdout
                expected_path.write_bytes(expected)
                forms.append(
                    f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
                    f"(insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string))) "
                    f"(wraw (with-temp-buffer (set-buffer-multibyte nil) "
                    f"(insert-file-contents-literally {json.dumps(str(weight_path))}) (buffer-string))) "
                    f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
                    f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
                    f"(actual (nl-llm-ggml-encode '{name} (nl-llm-ggml-decode 'f32 raw {count}) "
                    f"(nl-llm-ggml-decode 'f32 wraw {count}))) (i 0)) "
                    f"(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
                    f"(setq i (1+ i))) "
                    f"(unless (= i (length expected)) (error \"{name} seed={seed} blocks={shape} "
                    f"byte=%d got=%d want=%d\" i (aref actual i) (aref expected i))))")
                cases += 1
    forms.append(f'(princ "IQ4 IMATRIX PASS cases={cases} seeds={len(seeds)} shapes={len(shapes)}\\n")')
    script = temp / "iq4-imatrix.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
