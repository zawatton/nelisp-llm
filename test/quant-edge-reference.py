#!/usr/bin/env python3
"""Run hand-selected binary edge cases against llama.cpp b13726."""
import base64
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
PATTERNS = [
    "zero", "all-ones", "alternating-55", "alternating-aa", "low-nibble",
    "high-nibble", "ascending", "descending", "first-bit", "last-bit",
]
HALF_SCALE = [0x3C00, 0xBC00, 0x0000, 0x8000, 0x0001,
              0x03FF, 0x0400, 0x7BFF, 0x3800, 0x4000]
FLOAT_BITS = [0x0000, 0x8000, 0x0001, 0x03FF, 0x0400,
              0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0xFC00]
TYPE_INFO = {
    "f16": (1, 1, 2), "bf16": (30, 1, 2), "q1_0": (41, 128, 18),
    "q2_0": (42, 64, 18), "q4_0": (2, 32, 18), "q4_1": (3, 32, 20),
    "q5_0": (6, 32, 22), "q5_1": (7, 32, 24), "q8_0": (8, 32, 34),
    "mxfp4": (39, 32, 17), "nvfp4": (40, 64, 36), "f8_e4m3": (43, 1, 1),
    "tq1_0": (34, 256, 54), "tq2_0": (35, 256, 66),
    "ptq1_0": (143, 128, 28),
    "iq4_nl": (20, 32, 18), "iq1_s": (19, 256, 50),
    "iq2_xxs": (16, 256, 66), "iq2_xs": (17, 256, 74),
    "iq3_xxs": (18, 256, 98), "iq3_s": (21, 256, 110), "iq2_s": (22, 256, 82), "iq1_m": (29, 256, 56),
    "q2_K": (10, 256, 84),
    "q6_K": (14, 256, 210),
    "q3_K": (11, 256, 110),
    "iq4_xs": (23, 256, 136),
    "q4_K": (12, 256, 144), "q5_K": (13, 256, 176),
}
F8_VALUES = [0x00, 0x01, 0x02, 0x7E, 0x80, 0xFE, 0x7F, 0xFF, 0x38, 0xB8]
HALF_LABELS = ["positive zero", "negative zero", "minimum subnormal",
               "maximum subnormal", "minimum normal", "+1", "-1",
               "maximum finite", "+infinity", "-infinity"]
BFLOAT_LABELS = ["positive zero", "negative zero", "minimum subnormal",
                 "maximum subnormal", "minimum normal", "+1", "-2",
                 "maximum finite", "+infinity", "-infinity"]
F8_LABELS = ["positive zero", "minimum subnormal", "subnormal mantissa 2",
             "maximum finite", "negative zero", "negative maximum finite",
             "NaN encoding 0x7f", "NaN encoding 0xff", "+1", "-1"]


def payload(pattern, length):
    if pattern == "zero":
        return bytes(length)
    if pattern == "all-ones":
        return b"\xff" * length
    if pattern == "alternating-55":
        return (b"\x55\xaa" * ((length + 1) // 2))[:length]
    if pattern == "alternating-aa":
        return (b"\xaa\x55" * ((length + 1) // 2))[:length]
    if pattern == "low-nibble":
        return b"\x0f" * length
    if pattern == "high-nibble":
        return b"\xf0" * length
    if pattern == "ascending":
        return bytes(i & 255 for i in range(length))
    if pattern == "descending":
        return bytes((255 - i) & 255 for i in range(length))
    if pattern == "first-bit":
        return b"\x01" + bytes(length - 1)
    return bytes(length - 1) + b"\x80"


cases = []
for name, (type_id, block, size) in TYPE_INFO.items():
    for index, pattern in enumerate(PATTERNS):
        if name in ("f16", "bf16"):
            bits = FLOAT_BITS[index]
            if name == "bf16":
                bits = [0x0000, 0x8000, 0x0001, 0x007F, 0x0080,
                        0x3F80, 0xC000, 0x7F7F, 0x7F80, 0xFF80][index]
            data = struct.pack("<H", bits)
        elif name == "f8_e4m3":
            data = bytes([F8_VALUES[index]])
        elif name in ("tq1_0", "tq2_0", "ptq1_0"):
            data = bytearray(size)
            data[:-2] = payload(pattern, size - 2)
            struct.pack_into("<H", data, size - 2, HALF_SCALE[index])
            data = bytes(data)
        elif name == "q2_K":
            data = bytearray(size)
            data[:80] = payload(pattern, 80)
            struct.pack_into("<HH", data, 80, HALF_SCALE[index], HALF_SCALE[9 - index])
            data = bytes(data)
        elif name == "q6_K":
            data = bytearray(size)
            data[:208] = payload(pattern, 208)
            struct.pack_into("<H", data, 208, HALF_SCALE[index])
            data = bytes(data)
        elif name == "q3_K":
            data = bytearray(size)
            data[:108] = payload(pattern, 108)
            struct.pack_into("<H", data, 108, HALF_SCALE[index])
            data = bytes(data)
        elif name in ("iq2_xxs", "iq2_xs", "iq3_xxs", "iq3_s", "iq2_s"):
            data = bytearray(size)
            struct.pack_into("<H", data, 0, HALF_SCALE[index])
            data[2:] = payload(pattern, size - 2)
            data = bytes(data)
        elif name == "iq1_s":
            data = bytearray(size)
            struct.pack_into("<H", data, 0, HALF_SCALE[index])
            data[2:] = payload(pattern, size - 2)
            data = bytes(data)
        elif name == "iq1_m":
            data = bytearray(payload(pattern, size))
            data[48:] = bytes(8)
            data = bytes(data)
        elif name == "iq4_xs":
            data = bytearray(size)
            struct.pack_into("<H", data, 0, HALF_SCALE[index])
            struct.pack_into("<H", data, 2, index * 0x1111)
            data[4:] = payload(pattern, size - 4)
            data = bytes(data)
        elif name in ("q4_K", "q5_K"):
            data = bytearray(size)
            struct.pack_into("<HH", data, 0, HALF_SCALE[index], HALF_SCALE[9 - index])
            data[4:] = payload(pattern, size - 4)
            data = bytes(data)
        else:
            data = bytearray(size)
            if name == "mxfp4":
                data[0] = [0, 1, 2, 127, 128, 254, 255, 64, 192, 127][index]
            elif name == "nvfp4":
                data[:4] = bytes(([0x00, 0x01, 0x7F, 0x38][index % 4],
                                  [0x3F, 0x40, 0x47, 0x7E][index % 4],
                                  [0xFF, 0x08, 0x38, 0x00][index % 4],
                                  [0x7F, 0x3F, 0x01, 0xFF][index % 4]))
            else:
                struct.pack_into("<H", data, 0, HALF_SCALE[index])
            if name in ("q4_1", "q5_1"):
                struct.pack_into("<H", data, 2, [0, 0x8000, 1, 0xBC00, 0x3800,
                                                  0x4000, 0xB800, 0x3C00,
                                                  0xFBFF, 0x0400][index])
            qoff = {"q1_0": 2, "q2_0": 2, "q4_0": 2, "q4_1": 4,
                    "q5_0": 6, "q5_1": 8, "q8_0": 2,
                    "mxfp4": 1, "nvfp4": 4, "iq4_nl": 2,
                    "q2_K": 16, "q6_K": 0, "q4_K": 16, "q5_K": 48}.get(name, 0)
            data[qoff:] = payload(pattern, size - qoff)
            data = bytes(data)
        label = (HALF_LABELS if name == "f16" else
                 BFLOAT_LABELS if name == "bf16" else
                 F8_LABELS if name == "f8_e4m3" else PATTERNS)[index]
        cases.append((name, label, data))

with tempfile.TemporaryDirectory(prefix="nl-quant-edge-") as tmp:
    tmpdir = Path(tmp)
    helper = tmpdir / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
        str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
        f"-Wl,-rpath,{LIB}", "-o", str(helper),
    ], check=True)
    expected = {}
    for name, (type_id, block, _size) in TYPE_INFO.items():
        selected = [(pattern, data) for typ, pattern, data in cases if typ == name]
        ref = subprocess.run([str(helper), str(type_id), str(block * len(selected))],
                             input=b"".join(data for _, data in selected),
                             stdout=subprocess.PIPE, check=True).stdout
        for index, (pattern, data) in enumerate(selected):
            expected[(name, pattern)] = (data, ref[index * block * 4:(index + 1) * block * 4])

    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
             "(require 'base64)"]
    for (name, pattern), (data, ref) in expected.items():
        block = TYPE_INFO[name][1]
        forms.append(
            f"(unless (equal (nl-llm-ggml-decode-to-f32-string '{name} "
            f"(base64-decode-string \"{base64.b64encode(data).decode()}\") {block}) "
            f"(base64-decode-string \"{base64.b64encode(ref).decode()}\")) "
            f"(error \"edge {name}/{pattern}\"))")
    forms.append(f'(princ "QUANT EDGE PASS cases={len(expected)}\\n")')
    script = tmpdir / "quant-edge.el"
    script.write_text("\n".join(forms) + "\n")
    runtimes = [
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "lisp")],
    ]
    for runtime in runtimes:
        subprocess.run(runtime + ["-l", str(script)], check=True)

if "--write-doc" in os.sys.argv:
    table = ["", "## Hand-selected b13726 edge cases", "",
             f"These {len(cases)} cases are compared byte-for-byte with the reference `to_float` output by `test/quant-edge-reference.py`.",
             "", "| # | Type | Header-derived edge pattern | Result |", "|---:|---|---|---|"]
    for number, (name, pattern, _data) in enumerate(cases, 1):
        table.append(f"| {number} | `{name}` | {pattern} | exact reference match |")
    doc = ROOT / "docs/quant.md"
    contents = doc.read_text()
    marker = "## Hand-selected b13726 edge cases"
    if marker in contents:
        contents = contents[:contents.index(marker)].rstrip()
    doc.write_text(contents + "\n" + "\n".join(table) + "\n")
