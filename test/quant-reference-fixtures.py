#!/usr/bin/env python3
"""Generate scalar float fixtures from llama.cpp b13726's ggml to_float."""
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
build = llama / "build"
libdir = build / "bin"
outdir = root / "test" / "fixtures" / "quant"
outdir.mkdir(parents=True, exist_ok=True)
helper = outdir / "quant-reference"
subprocess.run([
    os.environ.get("CC", "cc"), "-O2", "-I", str(llama / "src/ggml/include"),
    str(root / "test/quant-reference.c"), "-L", str(libdir), "-lggml-base",
    f"-Wl,-rpath,{libdir}", "-o", str(helper),
], check=True)
(outdir / "types.tsv").write_bytes(
    subprocess.run([str(helper), "--types"], stdout=subprocess.PIPE, check=True).stdout)

for name, type_id, words in (
    ("f16", 1, bytes.fromhex("003c00c00100ff7b")),
    ("bf16", 30, bytes.fromhex("803f00c001007f7f")),
    ("q4_0", 2, bytes.fromhex("003c") + bytes(range(16))),
    ("q4_1", 3, bytes.fromhex("003800bc") + bytes((i | (i << 4) for i in range(16)))),
    ("q5_0", 6, bytes.fromhex("003cffffffff") + bytes(range(16))),
    ("q5_1", 7, bytes.fromhex("003800bcaaaaaaaa") + bytes((i | (i << 4) for i in range(16)))),
    ("q8_0", 8, bytes.fromhex("003c") + bytes((i & 255 for i in range(-16, 16)))),
    ("q8_1", 9, bytes.fromhex("003c003c") + bytes((i & 255 for i in range(-16, 16)))),
    ("q8_K", 15, bytes.fromhex("0000803f") + bytes((i & 255 for i in range(-128, 128))) + bytes(32)),
    ("q1_0", 41, bytes.fromhex("003c") + bytes.fromhex("55" * 16)),
    ("q2_0", 42, bytes.fromhex("003c") + bytes(range(16))),
    ("mxfp4", 39, bytes([127]) + bytes((i | (i << 4) for i in range(16)))),
    ("nvfp4", 40, bytes.fromhex("383f4047") + bytes(range(32))),
    ("f8_e4m3", 43, bytes.fromhex("0001027e80fe7f")),
    ("tq1_0", 34, bytes(range(52)) + bytes.fromhex("003c")),
    ("tq2_0", 35, bytes(range(64)) + bytes.fromhex("003c")),
    ("ptq1_0", 143, bytes(range(26)) + bytes.fromhex("003c")),
    ("iq4_nl", 20, bytes.fromhex("003c") + bytes(range(16))),
    ("iq1_s", 19, bytes.fromhex("003c") + bytes(range(32)) + bytes(sum(([(((ib + 1) << 12) | ((ib & 1) << 15) | ((ib * 7 & 7)) | (((ib + 1) & 7) << 3) | (((ib + 2) & 7) << 6) | (((ib + 3) & 7) << 9)) & 255, (((ib + 1) << 12) | ((ib & 1) << 15) | ((ib * 7 & 7)) | (((ib + 1) & 7) << 3) | (((ib + 2) & 7) << 6) | (((ib + 3) & 7) << 9)) >> 8] for ib in range(8)), []))),
    ("iq2_xxs", 16, bytes.fromhex("003c") + bytes(range(64))),
    ("iq2_xs", 17, bytes.fromhex("003c") + bytes(range(64)) + bytes(range(8))),
    ("iq3_xxs", 18, bytes.fromhex("003c") + bytes(range(96))),
    ("iq3_s", 21, bytes.fromhex("003c") + bytes(range(108))),
    ("iq2_s", 22, bytes.fromhex("003c") + bytes(range(80))),
    ("iq1_m", 29, bytes(range(56))),
    ("q2_K", 10, bytes(range(16)) + bytes(range(64)) + bytes.fromhex("003c0038")),
    ("q3_K", 11, bytes(range(108)) + bytes.fromhex("003c")),
    ("iq4_xs", 23, bytes.fromhex("003c7856") + bytes(range(132))),
    ("q6_K", 14, bytes(range(192)) + bytes((i * 17) & 255 for i in range(16)) + bytes.fromhex("003c")),
    ("q4_K", 12, bytes.fromhex("003c0038") + bytes(range(12)) + bytes(range(128))),
    ("q5_K", 13, bytes.fromhex("003c0038") + bytes(range(12)) + bytes(range(32)) + bytes(range(128))),
):
    (outdir / f"{name}.input").write_bytes(words)
    count = {"q1_0": 128, "q2_0": 64, "mxfp4": 32, "nvfp4": 64,
             "f8_e4m3": 7, "tq1_0": 256, "tq2_0": 256, "ptq1_0": 128,
             "iq4_nl": 32, "iq1_s": 256, "iq2_xxs": 256, "iq2_xs": 256, "iq3_xxs": 256, "iq3_s": 256, "iq2_s": 256, "iq1_m": 256, "iq4_xs": 256, "q8_K": 256, "q2_K": 256, "q3_K": 256, "q6_K": 256,
             "q4_K": 256, "q5_K": 256}.get(
        name, 32 if name.startswith(("q4_", "q5_", "q8_")) else 4)
    expected = subprocess.run([str(helper), str(type_id), str(count)], input=words,
                              stdout=subprocess.PIPE, check=True).stdout
    (outdir / f"{name}.f32").write_bytes(expected)
helper.unlink()
