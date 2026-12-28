#!/usr/bin/env python3
"""Generate a tiny GGUF and expected values through the b13726 reference."""

import json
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
    tensor_fixture = root / "fixtures" / "gguf-tensors.gguf"
    expected_path = root / "fixtures" / "gguf-metadata.json"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.unlink(missing_ok=True)
    tensor_fixture.unlink(missing_ok=True)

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

    import numpy as np
    tensor_writer = GGUFWriter(str(tensor_fixture), "llama")
    tensor_writer.add_tensor("test.f32", np.array([[1.25, -2.5], [3.0, 4.75]], dtype=np.float32))
    tensor_writer.add_tensor("test.f16", np.array([0.5, -1.0, 2.0, 8.0], dtype=np.float16))
    tensor_writer.write_header_to_file()
    tensor_writer.write_kv_data_to_file()
    tensor_writer.write_tensors_to_file()
    tensor_writer.close()
    tensor_reader = GGUFReader(str(tensor_fixture))
    expected["tensors"] = [
        {"name": tensor.name, "dims": tensor.shape.tolist(),
         "type": int(tensor.tensor_type), "offset": int(tensor.field.parts[-1][0]),
         "bytes": tensor.data.tobytes().hex()}
        for tensor in tensor_reader.tensors
    ]
    expected_path.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    if fixture.stat().st_size >= 300 * 1024 or tensor_fixture.stat().st_size >= 300 * 1024:
        raise SystemExit("generated GGUF fixture exceeds 300 KB")
    print(f"reference generated {fixture.stat().st_size}-byte metadata fixture and "
          f"{tensor_fixture.stat().st_size}-byte tensor fixture")


if __name__ == "__main__":
    main()
