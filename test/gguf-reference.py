#!/usr/bin/env python3
"""Generate a tiny GGUF and expected values through the b13726 reference."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402


def plain(value):
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, tuple):
        return [plain(item) for item in value]
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def main():
    root = Path(__file__).resolve().parent
    fixture = root / "fixtures" / "gguf-metadata.gguf"
    expected_path = root / "fixtures" / "gguf-metadata.json"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.unlink(missing_ok=True)

    values = [
        ("u8", 250, GGUFValueType.UINT8),
        ("i8", -100, GGUFValueType.INT8),
        ("u16", 65000, GGUFValueType.UINT16),
        ("i16", -1234, GGUFValueType.INT16),
        ("u32", 4000000000, GGUFValueType.UINT32),
        ("i32", -2000000000, GGUFValueType.INT32),
        ("f32", 1.25, GGUFValueType.FLOAT32),
        ("bool", True, GGUFValueType.BOOL),
        ("string", "GGUF λ", GGUFValueType.STRING),
        ("u64", 9223372036854775815, GGUFValueType.UINT64),
        ("i64", -4611686018427387904, GGUFValueType.INT64),
        ("f64", -3.125, GGUFValueType.FLOAT64),
    ]
    arrays = [
        ("au8", [0, 255], GGUFValueType.UINT8),
        ("ai8", [-128, 127], GGUFValueType.INT8),
        ("au16", [0, 65535], GGUFValueType.UINT16),
        ("ai16", [-32768, 32767], GGUFValueType.INT16),
        ("au32", [0, 4294967295], GGUFValueType.UINT32),
        ("ai32", [-2147483648, 2147483647], GGUFValueType.INT32),
        ("af32", [-1.5, 2.25], GGUFValueType.FLOAT32),
        ("abool", [False, True], GGUFValueType.BOOL),
        ("astring", ["", "λ"], GGUFValueType.STRING),
        ("au64", [0, 18446744073709551615], GGUFValueType.UINT64),
        ("ai64", [-9223372036854775808, 9223372036854775807], GGUFValueType.INT64),
        ("af64", [-0.125, 100.5], GGUFValueType.FLOAT64),
    ]

    writer = GGUFWriter(str(fixture), "llama")
    for key, value, value_type in values:
        writer.add_key_value("test." + key, value, value_type)
    for key, value, value_type in arrays:
        writer.add_key_value("test." + key, value, GGUFValueType.ARRAY, value_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reader = GGUFReader(str(fixture))
    expected = {
        "version": int(reader.fields["GGUF.version"].contents()),
        "values": {
            "test." + key: plain(reader.fields["test." + key].contents())
            for key, _, _ in values + arrays
        },
    }
    expected_path.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    if fixture.stat().st_size >= 300 * 1024:
        raise SystemExit("generated GGUF fixture exceeds 300 KB")
    print(f"reference generated {fixture.stat().st_size}-byte fixture and expected values")


if __name__ == "__main__":
    main()
