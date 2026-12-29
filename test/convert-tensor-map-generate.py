#!/usr/bin/env python3
"""Generate TensorNameMap lookups from b13726's gguf-py implementation."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import gguf


def add_model(models, arch, blocks, seed, label):
    reference = gguf.get_tensor_name_map(arch, blocks)
    rng = random.Random(seed)
    keys = list(reference.mapping)
    block_keys = [key for key in keys if re.search(r"\.\d+\.", key)]
    chosen = []
    if keys:
        chosen.append(rng.choice(keys))
    if keys:
        chosen.append(keys[seed % len(keys)])
    if block_keys:
        chosen.append(rng.choice(block_keys))
    if keys:
        chosen.append(keys[-1])
    queries = []
    for index, key in enumerate(dict.fromkeys(chosen)):
        suffixes = [".weight", ".bias", ".input_scale", ".__convert_probe__"]
        suffix = suffixes[(seed + index) % len(suffixes)]
        cases = [(key, [])]
        if index == 0:
            cases.append((key + suffix, [suffix]))
        for query, try_suffixes in cases:
            result = reference.get_type_and_name(query, try_suffixes=try_suffixes)
            queries.append({"key": query, "suffixes": try_suffixes,
                            "result": None if result is None else [result[0].name, result[1]]})
    for query in ("__unknown_tensor__", f"{arch.name}.missing.weight"):
        result = reference.get_type_and_name(query, try_suffixes=(".weight",))
        queries.append({"key": query, "suffixes": [".weight"],
                        "result": None if result is None else [result[0].name, result[1]]})
    models.append({"label": label, "architecture": arch.name,
                   "blocks": blocks, "queries": queries})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    models = []
    architectures = list(gguf.MODEL_TENSORS)
    for index, arch in enumerate(architectures):
        add_model(models, arch, [0, 1, 2, 4, 8][index % 5], index * 19 + 7,
                  f"all-arch-{index}")
    for seed in range(32):
        rng = random.Random(seed)
        for _ in range(2):
            arch = rng.choice(architectures)
            blocks = rng.choice([0, 1, 3, 7, 16, 32])
            add_model(models, arch, blocks, seed * 101 + len(models),
                      f"seed-{seed}-case-{len(models)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(models, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    print(f"generated {sum(len(x['queries']) for x in models)} tensor-map lookups across {len(models)} maps")


if __name__ == "__main__":
    main()
