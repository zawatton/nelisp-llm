#!/usr/bin/env python3
"""Create new-writer golden bytes and randomized records using b13726."""
import json
import random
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


seed = 0x77517E2
rng = random.Random(seed)
random_records = []
random_path = Path("/tmp/gguf-writer-random-reference.gguf")
random_writer = GGUFWriter(random_path, "test")
types = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12)
limits = {
    0: (0, 255), 1: (-128, 127), 2: (0, 65535), 3: (-32768, 32767),
    4: (0, 2**32 - 1), 5: (-2**31, 2**31 - 1),
    10: (0, 2**64 - 1), 11: (-2**63, 2**63 - 1),
}


def value_for(kind):
    """Return a seeded scalar supported by the b13726 metadata writer."""
    if kind in limits:
        low, high = limits[kind]
        return rng.randint(low, high)
    if kind == 6 or kind == 12:
        return round(rng.uniform(-100000, 100000), 6)
    if kind == 7:
        return bool(rng.randrange(2))
    if kind == 8:
        alphabet = "abc XYZ λ水🙂"
        return "".join(rng.choice(alphabet) for _ in range(rng.randrange(13)))
    raise ValueError(kind)


for index in range(1000):
    key = f"random.{index:04d}"
    if rng.randrange(4) == 0:
        subtype = rng.choice(types)
        value = [value_for(subtype) for _ in range(rng.randrange(6))]
        random_writer.add_key_value(key, value, GGUFValueType.ARRAY,
                                    GGUFValueType(subtype))
        record = {"key": key, "type": 9, "subtype": subtype, "value": value}
    else:
        kind = rng.choice(types)
        value = value_for(kind)
        random_writer.add_key_value(key, value, GGUFValueType(kind))
        record = {"key": key, "type": kind, "value": value}
    random_records.append(record)
random_writer.write_header_to_file()
random_writer.write_kv_data_to_file()
random_writer.write_tensors_to_file()
random_writer.close()
Path("/tmp/gguf-writer-random-reference.json").write_text(
    json.dumps({"seed": seed, "records": random_records}, ensure_ascii=False))
print(f"reference wrote 1,000 random writer records with seed {seed}")
