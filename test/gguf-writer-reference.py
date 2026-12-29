#!/usr/bin/env python3
"""Create new-writer golden bytes using the b13726 GGUFWriter."""
import sys
from pathlib import Path
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFValueType, GGUFWriter  # noqa: E402
path = Path("test/fixtures/gguf-writer-reference.gguf")
writer = GGUFWriter(path, "test")
writer.add_uint16("sample.u16", 513)
writer.add_bool("sample.flag", True)
writer.add_key_value("sample.au8", [0, 255], GGUFValueType.ARRAY, GGUFValueType.UINT8)
writer.add_float32("sample.f32", 1.25)
writer.add_float64("sample.f64", -3.125)
writer.add_float32("sample.f32sub", 1e-40)
writer.add_float32("sample.f32inf", float("inf"))
writer.add_float64("sample.f64nan", float("nan"))
writer.add_string("sample.text", "reference λ")
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
if path.stat().st_size >= 300 * 1024:
    raise SystemExit("writer fixture too large")
print(f"reference wrote {path.stat().st_size} bytes")

import numpy as np

tensor_path = Path("test/fixtures/gguf-writer-tensor-reference.gguf")
tensor_writer = GGUFWriter(tensor_path, "test")
tensor_writer.add_tensor("tensor.f16", np.array([0.5, -1.0], dtype=np.float16))
tensor_writer.add_tensor("tensor.f32", np.array([1.0], dtype=np.float32))
tensor_writer.write_header_to_file()
tensor_writer.write_kv_data_to_file()
tensor_writer.write_tensors_to_file()
tensor_writer.close()
if tensor_path.stat().st_size >= 300 * 1024:
    raise SystemExit("tensor writer fixture too large")
print(f"reference wrote {tensor_path.stat().st_size}-byte tensor writer fixture")

duplicate_path = Path("test/fixtures/gguf-writer-duplicate-reference.gguf")
duplicate_writer = GGUFWriter(duplicate_path, "test")
duplicate_writer.add_string("sample.duplicate", "first")
duplicate_writer.add_uint32("sample.middle", 17)
duplicate_writer.add_string("sample.duplicate", "last")
duplicate_writer.write_header_to_file()
duplicate_writer.write_kv_data_to_file()
duplicate_writer.write_tensors_to_file()
duplicate_writer.close()
if duplicate_path.stat().st_size >= 300 * 1024:
    raise SystemExit("duplicate writer fixture too large")
print(f"reference wrote {duplicate_path.stat().st_size}-byte duplicate writer fixture")
