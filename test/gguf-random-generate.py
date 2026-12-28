#!/usr/bin/env python3
"""Generate 1,000 seeded values and expected contents with b13726 GGUFReader."""

import json
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

SEED = 20260307
SCALARS = [
    GGUFValueType.UINT8, GGUFValueType.INT8,
    GGUFValueType.UINT16, GGUFValueType.INT16,
    GGUFValueType.UINT32, GGUFValueType.INT32,
    GGUFValueType.FLOAT32, GGUFValueType.BOOL,
    GGUFValueType.STRING, GGUFValueType.UINT64,
    GGUFValueType.INT64, GGUFValueType.FLOAT64,
]
RANGES = {
    GGUFValueType.UINT8: (0, 255), GGUFValueType.INT8: (-128, 127),
    GGUFValueType.UINT16: (0, 65535), GGUFValueType.INT16: (-32768, 32767),
    GGUFValueType.UINT32: (0, 4294967295), GGUFValueType.INT32: (-2147483648, 2147483647),
    GGUFValueType.UINT64: (0, 18446744073709551615),
    GGUFValueType.INT64: (-9223372036854775808, 9223372036854775807),
}


def plain(value):
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def random_value(rng, kind):
    if kind in RANGES:
        low, high = RANGES[kind]
        return rng.randint(low, high)
    if kind == GGUFValueType.BOOL:
        return bool(rng.getrandbits(1))
    if kind == GGUFValueType.STRING:
        alphabet = ["a", "Z", "λ", "界", "🙂", " ", "", "\n"]
        return "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 9)))
    if kind == GGUFValueType.FLOAT32:
        value = rng.uniform(-1.0e25, 1.0e25)
        return struct.unpack("<f", struct.pack("<f", value))[0]
    if kind == GGUFValueType.FLOAT64:
        return rng.uniform(-1.0e200, 1.0e200)
    raise AssertionError(kind)


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gguf-random")
    outdir.mkdir(parents=True, exist_ok=True)
    fixture = outdir / "random.gguf"
    expected_file = outdir / "expected.json"
    rng = random.Random(SEED)
    writer = GGUFWriter(str(fixture), "llama")
    names = []
    for index in range(1000):
        key = f"random.{index:04d}"
        if index % 2:
            element_type = rng.choice(SCALARS)
            values = [random_value(rng, element_type) for _ in range(rng.randrange(0, 7))]
            writer.add_key_value(key, values, GGUFValueType.ARRAY, element_type)
        else:
            kind = rng.choice(SCALARS)
            writer.add_key_value(key, random_value(rng, kind), kind)
        names.append(key)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reader = GGUFReader(str(fixture))
    expected = {key: plain(reader.fields[key].contents()) for key in names}
    expected_file.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    print(f"seed={SEED} cases={len(names)} bytes={fixture.stat().st_size}")


if __name__ == "__main__":
    main()
