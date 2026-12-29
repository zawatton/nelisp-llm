#!/usr/bin/env python3
"""Compare 1,000 seeded random blocks with llama.cpp b13726 to_float."""
import base64
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SEED = 0x31CC27
TYPES = [
    ("f16", 1, 1, 2), ("bf16", 30, 1, 2), ("q1_0", 41, 128, 18),
    ("q2_0", 42, 64, 18), ("q4_0", 2, 32, 18), ("q4_1", 3, 32, 20),
    ("q5_0", 6, 32, 22), ("q5_1", 7, 32, 24), ("q8_0", 8, 32, 34),
    ("q8_1", 9, 32, 36),
    ("q8_K", 15, 256, 292),
    ("mxfp4", 39, 32, 17), ("nvfp4", 40, 64, 36), ("f8_e4m3", 43, 1, 1),
    ("tq1_0", 34, 256, 54), ("tq2_0", 35, 256, 66),
    ("ptq1_0", 143, 128, 28),
    ("iq4_nl", 20, 32, 18), ("iq1_s", 19, 256, 50),
    ("iq2_xxs", 16, 256, 66), ("iq2_xs", 17, 256, 74), ("iq3_xxs", 18, 256, 98), ("iq3_s", 21, 256, 110), ("iq2_s", 22, 256, 82), ("iq1_m", 29, 256, 56),
    ("q2_K", 10, 256, 84),
    ("q6_K", 14, 256, 210),
    ("q3_K", 11, 256, 110),
    ("iq4_xs", 23, 256, 136),
    ("q4_K", 12, 256, 144), ("q5_K", 13, 256, 176),
]
rng = random.Random(SEED)
samples = {name: [] for name, *_ in TYPES}
for case in range(1000):
    name, type_id, block, size = TYPES[case % len(TYPES)]
    data = bytearray(rng.randbytes(size))
    if name == "f16":
        data[1] &= 0x83
    elif name == "bf16":
        data[1] &= 0x80
    elif name == "mxfp4":
        data[0] = rng.randrange(256)
    elif name == "f8_e4m3":
        if data[0] & 0x7F == 0x7F:
            data[0] ^= 1
    elif name == "nvfp4":
        pass
    elif name in ("tq1_0", "tq2_0", "ptq1_0"):
        data[-2:] = b"\x00\x3c"
    elif name == "q2_K":
        data[80:84] = b"\x00\x3c\x00\x38"
    elif name == "q6_K":
        data[208:210] = b"\x00\x3c"
    elif name == "q3_K":
        data[108:110] = b"\x00\x3c"
    elif name == "iq1_m":
        pass
    elif name == "iq4_xs":
        data[:2] = b"\x00\x3c"
    elif name in ("iq2_xxs", "iq2_xs", "iq3_xxs", "iq3_s", "iq2_s"):
        data[0:2] = b"\x00\x3c"
    elif name == "q8_K":
        data[:4] = b"\x00\x00\x80\x3f"
    elif name in ("q4_K", "q5_K"):
        data[:4] = b"\x00\x3c\x00\x38"
    else:
        data[0:2] = b"\x00\x3c"
        if name in ("q4_1", "q5_1"):
            data[2:4] = b"\x00\xbc"
    samples[name].append(bytes(data))

with tempfile.TemporaryDirectory(prefix="nl-quant-random-") as tmp:
    tmpdir = Path(tmp)
    helper = tmpdir / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
        str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
        f"-Wl,-rpath,{LIB}", "-o", str(helper),
    ], check=True)

    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
             "(require 'base64)"]
    for name, type_id, block, _size in TYPES:
        inputs = b"".join(samples[name])
        expected = subprocess.run(
            [str(helper), str(type_id), str(block * len(samples[name]))],
            input=inputs, stdout=subprocess.PIPE, check=True).stdout
        for index, sample in enumerate(samples[name]):
            got_part = base64.b64encode(expected[index * block * 4:(index + 1) * block * 4]).decode()
            input_part = base64.b64encode(sample).decode()
            forms.append(
                f"(let ((actual (nl-llm-ggml-decode-to-f32-string '{name} "
                f"(base64-decode-string \"{input_part}\") {block})) "
                f"(expected (base64-decode-string \"{got_part}\")) (i 0)) "
                f"(while (and (< i (length expected)) (= (aref actual i) (aref expected i))) "
                f"(setq i (1+ i))) "
                f"(unless (= i (length expected)) (error \"seed={SEED} type={name} case={index} byte=%d got=%d want=%d\" "
                f"i (aref actual i) (aref expected i))))")
    forms.append(f'(princ "QUANT RANDOM PASS seed={SEED} cases=1000\\n")')
    script = tmpdir / "quant-random.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
