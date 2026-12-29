#!/usr/bin/env python3
"""Generate broad deterministic GGUF metadata cases and read them with b13726."""

import json
import random
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import (GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader,
                  GGUFValueType, GGUFWriter)  # noqa: E402

KINDS = [
    GGUFValueType.UINT8, GGUFValueType.INT8, GGUFValueType.UINT16,
    GGUFValueType.INT16, GGUFValueType.UINT32, GGUFValueType.INT32,
    GGUFValueType.FLOAT32, GGUFValueType.BOOL, GGUFValueType.STRING,
    GGUFValueType.UINT64, GGUFValueType.INT64, GGUFValueType.FLOAT64,
]
RANGES = {
    GGUFValueType.UINT8: (0, 255), GGUFValueType.INT8: (-128, 127),
    GGUFValueType.UINT16: (0, 65535), GGUFValueType.INT16: (-32768, 32767),
    GGUFValueType.UINT32: (0, 4294967295), GGUFValueType.INT32: (-2147483648, 2147483647),
    GGUFValueType.UINT64: (0, 18446744073709551615),
    GGUFValueType.INT64: (-9223372036854775808, 9223372036854775807),
}
SEEDS = [20260307 + n * 104729 for n in range(64)]


def plain(value):
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def value(rng, kind):
    if kind in RANGES:
        low, high = RANGES[kind]
        if rng.randrange(4) == 0:
            return rng.choice([low, high, 0, min(high, 1), max(low, -1)])
        return rng.randint(low, high)
    if kind == GGUFValueType.BOOL:
        return bool(rng.getrandbits(1))
    if kind == GGUFValueType.STRING:
        alphabet = ["a", "Z", "λ", "界", "🙂", " ", "", "\n", "\t", "é", "𝄞"]
        return "".join(rng.choice(alphabet) for _ in range(rng.choice([0, 1, 2, 9, 63, 255])))
    if kind == GGUFValueType.FLOAT32:
        raw = rng.choice([0, 1, 0x80000000, 0x3f800000, 0xbf800000,
                          (rng.getrandbits(1) << 31) | (rng.randrange(0xff) << 23)
                          | rng.getrandbits(23)])
        return struct.unpack("<f", struct.pack("<I", raw))[0]
    if kind == GGUFValueType.FLOAT64:
        raw = rng.choice([0, 1, 0x8000000000000000, 0x3ff0000000000000,
                          0xbff0000000000000,
                          (rng.getrandbits(1) << 63) | (rng.randrange(0x7ff) << 52)
                          | rng.getrandbits(52)])
        return struct.unpack("<d", struct.pack("<Q", raw))[0]
    raise AssertionError(kind)


def make_one(outdir, seed):
    rng = random.Random(seed)
    fixture = outdir / f"random-{seed}.gguf"
    expected_file = outdir / f"expected-{seed}.json"
    writer = GGUFWriter(str(fixture), "llama")
    names = []
    for index in range(192):
        key = f"r{seed:x}.{index:03d}"
        kind = rng.choice(KINDS)
        mode = rng.choices(["scalar", "array"], weights=[4, 6])[0]
        if mode == "scalar":
            writer.add_key_value(key, value(rng, kind), kind)
        else:
            length = rng.choice([0, 1, 2, 3, 7, 31, 128])
            writer.add_key_value(key, [value(rng, kind) for _ in range(length)],
                                 GGUFValueType.ARRAY, kind)
        names.append(key)
    tensor_types = sorted(GGMLQuantizationType, key=int)
    seed_index = SEEDS.index(seed)
    selected_types = [tensor_types[(seed_index * 3 + offset) % len(tensor_types)]
                      for offset in range(3)]
    selected_types.append(rng.choice(tensor_types))
    for index, tensor_type in enumerate(selected_types):
        block, block_bytes = GGML_QUANT_SIZES[tensor_type]
        rank = rng.randrange(1, 5)
        dims = [rng.randrange(1, 5) for _ in range(rank - 1)]
        dims.append(block * rng.randrange(0, 5))
        byte_shape = [*dims[:-1], dims[-1] // block * block_bytes]
        byte_count = 1
        for dimension in byte_shape:
            byte_count *= dimension
        raw = bytes(rng.getrandbits(8) for _ in range(byte_count))
        array = np.frombuffer(raw, dtype=np.uint8).copy().reshape(byte_shape)
        writer.add_tensor(f"random.tensor.{index}", array, raw_dtype=tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if seed % 2:
        data = bytearray(fixture.read_bytes())
        data[4:8] = (2).to_bytes(4, "little")
        fixture.write_bytes(data)
    reader = GGUFReader(str(fixture))
    expected = {key: plain(reader.fields[key].contents()) for key in names}
    expected_file.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    tensors = [{"name": tensor.name, "type": int(tensor.tensor_type),
                "dims": [int(value) for value in tensor.shape],
                "bytes_hex": tensor.data.tobytes().hex()}
               for tensor in reader.tensors]
    (outdir / f"expected-tensors-{seed}.json").write_text(
        json.dumps(tensors), encoding="utf-8")
    import subprocess
    subprocess.run(["/tmp/llama-ref/build/bin/llama-gguf", str(fixture), "r", "1"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return fixture.stat().st_size, len(names)


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/gguf-random")
    outdir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    total_values = 0
    tensor_cases = 0
    for seed in SEEDS:
        size, count = make_one(outdir, seed)
        if size >= 300_000:
            raise SystemExit(f"fixture exceeds 300 KB: seed={seed} bytes={size}")
        total_bytes += size
        total_values += count
        tensor_cases += len(json.loads((outdir / f"expected-tensors-{seed}.json").read_text()))
    print(f"seeds={','.join(map(str, SEEDS))} metadata={total_values} tensors={tensor_cases} "
          f"tensor_types=37 max_fixture_bytes<300000 total_bytes={total_bytes}")


if __name__ == "__main__":
    main()
