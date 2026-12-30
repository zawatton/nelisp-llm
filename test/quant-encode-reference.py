#!/usr/bin/env python3
"""Reference compare encoders with a shared raw little-endian f32 file."""
import ctypes
import os
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SEED = int(os.environ.get("QUANT_ENCODER_SEED", "657520"))
rng = random.Random(SEED)
max_blocks = int(os.environ.get("QUANT_ENCODER_BLOCKS", "1000"))
patterns = ("uniform", "gaussian", "sparse", "ramp", "bimodal", "constant", "plateau")
all_types = (("q4_0", 2, 18), ("q4_1", 3, 20), ("q5_0", 6, 22),
             ("q5_1", 7, 24), ("q1_0", 41, 18), ("q2_0", 42, 18),
             ("f8_e4m3", 43, 1), ("mxfp4", 39, 17), ("nvfp4", 40, 36),
             ("tq2_0", 35, 66), ("tq1_0", 34, 54), ("ptq1_0", 143, 28),
             ("iq3_xxs", 18, 98), ("iq3_s", 21, 110),
             ("iq4_nl", 20, 18), ("iq4_xs", 23, 136),
             ("q8_K", 15, 292), ("q2_K", 10, 84),
             ("q8_0", 8, 34), ("q8_1", 9, 36), ("q3_K", 11, 110), ("q4_K", 12, 144), ("q5_K", 13, 176), ("q6_K", 14, 210))
selected = os.environ.get("QUANT_ENCODER_FILTER")
types = tuple(item for item in all_types if not selected or item[0] == selected)
ggml = ctypes.CDLL(str(LIB / "libggml-base.so"))
ggml.ggml_blck_size.argtypes = [ctypes.c_int]
ggml.ggml_blck_size.restype = ctypes.c_int
input_bytes = 0
with tempfile.TemporaryDirectory(prefix="nl-encode-reference-") as temp:
    temp = Path(temp)
    helper = temp / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for type_index, (name, type_id, block_bytes) in enumerate(types):
        values_per_block = ggml.ggml_blck_size(type_id)
        shape_blocks = 1 + ((max_blocks + 3 * type_index) % 13)
        values = []
        for block in range(shape_blocks):
            sigma = 10.0 ** rng.uniform(-6, 3)
            pattern = patterns[(block + type_index) % len(patterns)]
            for i in range(values_per_block):
                if pattern == "uniform":
                    value = rng.uniform(-12, 12) * sigma
                elif pattern == "gaussian":
                    value = rng.gauss(0, 3) * sigma
                elif pattern == "sparse":
                    # Preserve one nonzero per 32-value lane region; the
                    # IQ4_NL callback has undefined output for a zero block.
                    value = (rng.uniform(-12, 12) * sigma
                             if i % min(32, values_per_block) == 0 or rng.randrange(8) == 0
                             else 0.0)
                elif pattern == "ramp":
                    value = (24 * i / max(1, values_per_block - 1) - 12) * sigma
                elif pattern == "bimodal":
                    value = (-1 if i & 1 else 1) * rng.uniform(0.5, 12) * sigma
                elif pattern == "constant":
                    value = rng.choice((-1, 1)) * sigma
                else:
                    value = (-1 if i < values_per_block // 2 else 1) * sigma
                values.append(struct.unpack("<f", struct.pack("<f", value))[0])
        raw = struct.pack("<" + "f" * len(values), *values)
        input_bytes += len(raw)
        input_path = temp / f"{name}.input-f32le.bin"
        input_path.write_bytes(raw)
        expected_path = temp / f"{name}.reference.bin"
        with input_path.open("rb") as source, expected_path.open("wb") as expected:
            subprocess.run([str(helper), "--encode", str(type_id), str(len(values))],
                           stdin=source, stdout=expected, check=True)
        forms.append(
            f"(let* ((raw (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(input_path))}) (buffer-string))) "
            f"(values (nl-llm-ggml-decode 'f32 raw {len(values)})) "
            f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
            f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
            f"(actual (nl-llm-ggml-encode '{name} values)) (i 0)) "
            "(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
            "(setq i (1+ i))) "
            f"(unless (= i (length expected)) (princ (format \"seed={SEED} {name} block=%d byte=%d got=%d want=%d actual-head=%S expected-head=%S actual-block=%S expected-block=%S\\n\" "
            f"(/ i {block_bytes}) (% i {block_bytes}) (aref actual i) (aref expected i) "
            f"(substring actual 0 (min 8 (length actual))) (substring expected 0 (min 8 (length expected))) "
            f"(substring actual (* (/ i {block_bytes}) {block_bytes}) (min (length actual) (* (1+ (/ i {block_bytes})) {block_bytes}))) "
            f"(substring expected (* (/ i {block_bytes}) {block_bytes}) (min (length expected) (* (1+ (/ i {block_bytes})) {block_bytes}))) )) "
            "(kill-emacs 1)) "
            f"(princ \"{name} ENCODE PASS seed={SEED} blocks={shape_blocks} values={len(values)}\\n\"))"
        )
    script = temp / "encode.el"
    script.write_text("\n".join(forms) + "\n")
    runtimes = (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch", "-L", str(ROOT / "lisp")]),
    )
    for label, runtime in runtimes:
        started = time.perf_counter()
        subprocess.run(runtime + ["-l", str(script)], check=True)
        elapsed = time.perf_counter() - started
        mib = input_bytes / (1024.0 * 1024.0)
        print(f"{label} differential encoder throughput={mib / elapsed:.2f} MiB/s "
              f"elapsed={elapsed:.2f}s types={len(types)} seed={SEED}")
