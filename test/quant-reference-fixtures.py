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

for name, type_id, words in (
    ("f16", 1, bytes.fromhex("003c00c00100ff7b")),
    ("bf16", 30, bytes.fromhex("803f00c001007f7f")),
    ("q4_0", 2, bytes.fromhex("003c") + bytes(range(16))),
    ("q4_1", 3, bytes.fromhex("003800bc") + bytes((i | (i << 4) for i in range(16)))),
):
    (outdir / f"{name}.input").write_bytes(words)
    count = 32 if name.startswith("q4_") else 4
    expected = subprocess.run([str(helper), str(type_id), str(count)], input=words,
                              stdout=subprocess.PIPE, check=True).stdout
    (outdir / f"{name}.f32").write_bytes(expected)
helper.unlink()
