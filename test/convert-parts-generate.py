#!/usr/bin/env python3
"""Generate local shard-name cases by executing b13726's source method."""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shutil
from pathlib import Path


def reference_method(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    model_base = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
    method = next(n for n in model_base.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "get_model_part_names")
    method.decorator_list = []
    env = {"Path": Path, "list": list, "os": os}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 "base.py", "exec"), env)
    return env[method.name]


def cases():
    hand = []
    prefixes = ["model", "model.", "pytorch_model", "consolidated", "", "x", ".model", "模型"]
    suffixes = [".safetensors", ".bin", ".pt", "", ".index.json", ".safetensor", ".BIN", ".weights"]
    for index, (prefix, suffix) in enumerate((p, s) for p in prefixes for s in suffixes):
        stem = f"part-{index:03d}"
        names = [prefix + stem + suffix, prefix + suffix,
                 prefix + stem + suffix + "x", "x" + prefix + stem + suffix,
                 prefix + stem + ".other", f"unrelated-{index}"]
        names = list(dict.fromkeys(name for name in names if name))
        hand.append((f"hand-{index:02d}", prefix, suffix, names))

    random_cases = []
    for seed in range(32):
        rng = random.Random(seed)
        for index in range(12):
            prefix = rng.choice(prefixes)
            suffix = rng.choice(suffixes)
            names = []
            for item in range(rng.randrange(0, 24)):
                middle = f"-{rng.randrange(10000):04d}-{item}"
                if rng.random() < 0.5:
                    name = prefix + middle + suffix
                else:
                    name = rng.choice(["", "x", "other-"]) + middle + rng.choice(suffixes)
                names.append(name)
            random_cases.append((f"seed-{seed}-case-{index}", prefix, suffix, names))
    return hand + random_cases, len(hand)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    lookup = reference_method(args.source)
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    all_cases, hand_count = cases()
    results = []
    for index, (name, prefix, suffix, names) in enumerate(all_cases):
        directory = args.output / f"case-{index:04d}"
        directory.mkdir()
        for entry in names:
            path = directory / entry
            if (len(entry) + index) % 5 == 0:
                path.mkdir()
            else:
                path.write_bytes(b"")
        expected = lookup(directory, prefix, suffix)
        results.append({"name": name, "directory": directory.name,
                        "prefix": prefix, "suffix": suffix,
                        "result": expected})
    (args.output / "parts-cases.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"generated {len(results)} shard cases from b13726 ({hand_count} hand, 32 seeds)")


if __name__ == "__main__":
    main()
