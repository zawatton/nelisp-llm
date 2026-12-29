#!/usr/bin/env python3
"""Create SentencePiece ModelProto cases from b13726's SPM GGUF data."""
import json
import random
import struct
import sys
from pathlib import Path

from gguf import GGUFReader

SOURCE = Path("/tmp/llama-ref/src/models/ggml-vocab-llama-spm.gguf")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
reader = GGUFReader(str(SOURCE))
pieces = reader.get_field("tokenizer.ggml.tokens").contents()
scores = reader.get_field("tokenizer.ggml.scores").contents()
types = reader.get_field("tokenizer.ggml.token_type").contents()

def varint(value):
    result = bytearray()
    while value > 0x7f:
        result.append((value & 0x7f) | 0x80)
        value >>= 7
    result.append(value)
    return bytes(result)

def field_bytes(number, value):
    return varint((number << 3) | 2) + varint(len(value)) + value

def model_proto(ids):
    data = bytearray()
    for ident in ids:
        text = str(pieces[ident]).encode("utf-8")
        piece = bytearray(field_bytes(1, text))
        piece += varint((2 << 3) | 5) + struct.pack("<f", float(scores[ident]))
        kind = int(types[ident])
        if kind != 1:
            piece += varint(3 << 3) + varint(kind)
        data += field_bytes(1, bytes(piece))
    return bytes(data)

reference_cases = []
for seed in range(32):
    rng = random.Random(seed)
    shape = seed % 8
    if shape == 0:
        ids = list(range(128))
    elif shape == 1:
        ids = sorted(rng.sample(range(len(pieces)), 96))
    elif shape == 2:
        ids = sorted({0, 1, 3, 259, *rng.sample(range(300, len(pieces)), 80)})
    elif shape == 3:
        ids = list(range(64)) + sorted(rng.sample(range(1000, len(pieces)), 64))
    elif shape == 4:
        ids = sorted(rng.sample(range(len(pieces)), 192))
    elif shape == 5:
        ids = list(range(256))
    elif shape == 6:
        ids = sorted(rng.sample(range(len(pieces)), 32))
    else:
        ids = list(range(16)) + sorted(rng.sample(range(5000, len(pieces)), 112))
    ids = sorted(set(ids))
    name = f"seed-{seed}.model"
    path = OUT / name
    path.write_bytes(model_proto(ids))
    token_list = [str(pieces[i]) for i in ids]
    score_list = [float(scores[i]) for i in ids]
    type_list = [int(types[i]) for i in ids]
    sizes = [len(ids), max(1, len(ids) - 3), len(ids) + 5, 0]
    for requested_size in sizes:
        size = requested_size if requested_size > 0 else len(ids)
        expected_tokens = [f"[PAD{i}]" for i in range(size)]
        expected_scores = [-10000.0] * size
        expected_types = [5] * size
        for index in range(min(size, len(ids))):
            expected_tokens[index] = token_list[index]
            expected_scores[index] = score_list[index]
            expected_types[index] = type_list[index]
        reference_cases.append({
            "model": str(path), "vocab_size": requested_size,
            "tokens": expected_tokens, "scores": expected_scores, "types": expected_types,
        })
Path(sys.argv[1] + ".json").write_text(json.dumps(reference_cases, ensure_ascii=False),
                                         encoding="utf-8")
print(f"generated {len(reference_cases)} padded SentencePiece vocab cases from b13726 GGUF data")
