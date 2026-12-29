#!/usr/bin/env python3
"""Create hand-picked GGUF header cases and ask llama.cpp b13726 for verdicts."""

import json
import os
import resource
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFValueType, GGUFWriter  # noqa: E402

REFERENCE = "/tmp/llama-ref/build/bin/llama-gguf"
BASE = Path(__file__).resolve().parent / "fixtures" / "gguf-metadata.gguf"


def u32(data, pos):
    return struct.unpack_from("<I", data, pos)[0]


def u64(data, pos):
    return struct.unpack_from("<Q", data, pos)[0]


def fields(data):
    count = u64(data, 16)
    pos = 24
    result = {}
    for _ in range(count):
        size = u64(data, pos)
        key = data[pos + 8:pos + 8 + size].decode("utf-8")
        pos += 8 + size
        kind = u32(data, pos)
        type_pos = pos
        pos += 4
        if kind == 9:
            sub_type = u32(data, pos)
            count = u64(data, pos + 4)
            value_pos = pos + 12
            if sub_type == 8:
                for _ in range(count):
                    length = u64(data, value_pos)
                    value_pos += 8 + length
            else:
                width = [1, 1, 2, 2, 4, 4, 4, 1, 8, 0, 8, 8, 8][sub_type]
                value_pos += count * width
            result[key] = (type_pos, pos, value_pos, kind)
        elif kind == 8:
            value_pos = pos + 8 + u64(data, pos)
            result[key] = (type_pos, pos, value_pos, kind)
            pos = value_pos
        else:
            width = [1, 1, 2, 2, 4, 4, 4, 1, 8, 0, 8, 8, 8][kind]
            result[key] = (type_pos, pos, pos + width, kind)
            pos += width
        if kind == 9:
            pos = value_pos
    return result


def run_reference(path):
    def no_core():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    completed = subprocess.run(
        [REFERENCE, str(path), "r", "1"], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, preexec_fn=no_core, check=False,
    )
    return completed.returncode == 0


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gguf-edge")
    outdir.mkdir(parents=True, exist_ok=True)
    base = BASE.read_bytes()
    loc = fields(base)
    cases = []

    def add(name, data):
        path = outdir / (name + ".gguf")
        path.write_bytes(data)
        cases.append({"name": name, "file": str(path), "reference": run_reference(path)})

    for i in range(4):
        data = bytearray(base)
        data[i] ^= 0x20
        add(f"magic-byte-{i}", data)
    for version in (0, 1, 2, 4, 0x03000000, 0xFFFFFFFF):
        data = bytearray(base)
        struct.pack_into("<I", data, 4, version)
        add(f"version-{version}", data)
    for end in range(20):
        add(f"truncated-{end}", base[:end])
    for name, count in (("tensor-count-one", 1), ("tensor-count-two", 2),
                        ("tensor-count-max", 0xFFFFFFFFFFFFFFFF)):
        data = bytearray(base)
        struct.pack_into("<Q", data, 8, count)
        add(name, data)
    for name, count in (("kv-count-zero", 0), ("kv-count-24", 24),
                        ("kv-count-26", 26), ("kv-count-max", 0xFFFFFFFFFFFFFFFF)):
        data = bytearray(base)
        struct.pack_into("<Q", data, 16, count)
        add(name, data)

    first_key_len = 24
    data = bytearray(base)
    struct.pack_into("<Q", data, first_key_len, 0)
    add("empty-first-key", data)
    data = bytearray(base)
    struct.pack_into("<Q", data, first_key_len, 0xFFFFFFFFFFFFFFFF)
    add("huge-first-key", data)
    data = bytearray(base)
    key_length_pos = loc["test.i8"][0] - 8 - len("test.i8")
    key_pos = key_length_pos + 8
    data[key_pos:key_pos + len("test.u8")] = b"test.u8"
    add("duplicate-first-key", data)
    data = bytearray(base)
    data[24 + 8] = 0
    add("nul-first-key", data)

    for value, name in ((13, "type-13"), (0xFFFFFFFF, "type-max")):
        data = bytearray(base)
        struct.pack_into("<I", data, loc["test.u8"][0], value)
        add(name, data)
    data = bytearray(base)
    data[loc["test.u8"][1]] = 0
    add("u8-value-zero", data)
    data = bytearray(base)
    data[loc["test.bool"][1]] = 2
    add("bool-scalar-two", data)
    data = bytearray(base)
    struct.pack_into("<Q", data, loc["test.string"][1], 0xFFFFFFFFFFFFFFFF)
    add("string-length-max", data)
    data = bytearray(base)
    struct.pack_into("<Q", data, loc["test.string"][1], 0)
    add("string-length-zero", data)
    data = bytearray(base)
    data[loc["test.string"][1] + 8] = 0xFF
    add("string-invalid-utf8", data)

    array_pos = loc["test.au8"][1]
    for value, name in ((13, "array-type-13"), (9, "nested-array-type"),
                        (0xFFFFFFFF, "array-type-max")):
        data = bytearray(base)
        struct.pack_into("<I", data, array_pos, value)
        add(name, data)
    for count, name in ((0, "array-length-zero"), (1, "array-length-one"),
                        (0xFFFFFFFFFFFFFFFF, "array-length-max")):
        data = bytearray(base)
        struct.pack_into("<Q", data, array_pos + 4, count)
        add(name, data)
    data = bytearray(base)
    data[loc["test.abool"][1] + 12] = 2
    add("bool-array-two", data)
    data = bytearray(base)
    struct.pack_into("<I", data, loc["test.af32"][1] + 12, 0x7F800000)
    add("float32-positive-infinity", data)

    aligned = bytearray(base)
    key = b"general.alignment"
    insert = 24
    aligned[insert:insert] = struct.pack("<Q", len(key)) + key + struct.pack("<I", 4) + struct.pack("<I", 32)
    struct.pack_into("<Q", aligned, 16, u64(base, 16) + 1)
    positions = fields(aligned)
    for value, name in ((0, "alignment-zero"), (3, "alignment-three"),
                        (1, "alignment-one"), (32, "alignment-32"),
                        (64, "alignment-64")):
        data = bytearray(aligned)
        struct.pack_into("<I", data, positions["general.alignment"][1], value)
        add(name, data)
    data = bytearray(aligned)
    struct.pack_into("<I", data, positions["general.alignment"][0], 10)
    add("alignment-type-int32", data)
    data = bytearray(aligned)
    struct.pack_into("<I", data, positions["general.alignment"][1], 0x80000000)
    add("alignment-high-bit", data)

    empty_array = outdir / "empty-array.gguf"
    writer = GGUFWriter(str(empty_array), "llama")
    writer.add_key_value("test.empty", [], GGUFValueType.ARRAY, GGUFValueType.UINT8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    cases.append({"name": "typed-empty-array", "file": str(empty_array),
                  "reference": run_reference(empty_array)})

    if len(cases) < 60:
        raise SystemExit(f"expected at least 60 hand cases, generated {len(cases)}")
    (outdir / "expected.json").write_text(json.dumps(cases), encoding="utf-8")
    print(f"reference checked {len(cases)} header cases")


if __name__ == "__main__":
    main()
