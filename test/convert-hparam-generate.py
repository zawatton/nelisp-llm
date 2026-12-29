#!/usr/bin/env python3
"""Generate hparam lookup cases by executing b13726 ModelBase.find_hparam."""

from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path
from types import SimpleNamespace


def reference_method(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    model_base = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
    method = next(n for n in model_base.body
                  if isinstance(n, ast.FunctionDef) and n.name == "find_hparam")
    env = {"Any": object, "Iterable": object}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 "base.py", "exec"), env)
    return env["find_hparam"]


def hand_cases():
    cases = []
    values = [None, False, True, 0, 1, -7, 1.25, "", "x", [], [1, 2], {}, {"x": 1}]
    for index, value in enumerate(values):
        cases.append((f"present-value-{index}", {"a": value}, ["a"], False))
        cases.append((f"priority-{index}", {"b": value, "c": "later"}, ["a", "b", "c"], False))
    for count in range(1, 18):
        keys = [f"missing-{i}" for i in range(count)]
        cases.append((f"required-missing-{count}", {}, keys, False))
        cases.append((f"optional-missing-{count}", {}, keys, True))
    cases.extend([
        ("present-null-before-later", {"a": None, "b": 9}, ["a", "b"], False),
        ("present-false-before-later", {"a": False, "b": 9}, ["a", "b"], False),
        ("present-zero-before-later", {"a": 0, "b": 9}, ["a", "b"], False),
        ("empty-keys-optional", {"a": 1}, [], True),
        ("empty-keys-required", {"a": 1}, [], False),
        ("duplicate-keys", {"b": 2}, ["b", "b"], False),
        ("unicode-keys", {"模型": 7}, ["missing", "模型"], False),
        ("punctuation-keys", {}, ["a-b", "x.y"], False),
    ])
    return cases


def random_cases():
    cases = []
    for seed in range(64):
        rng = random.Random(seed)
        for index in range(20):
            keys = [f"k{rng.randrange(16)}" for _ in range(rng.randrange(0, 8))]
            values = [None, False, True, 0, rng.randrange(-1000, 1001),
                      rng.random(), "", "value", [], [1, 2], {}, {"n": seed}]
            hparams = {}
            for key in set(keys):
                if rng.random() < 0.5:
                    hparams[key] = rng.choice(values)
            cases.append((f"seed-{seed}-case-{index}", hparams, keys,
                          bool(rng.randrange(2))))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    lookup = reference_method(args.source)
    results = []
    for name, hparams, keys, optional in hand_cases() + random_cases():
        case = {"name": name, "hparams": hparams, "keys": keys, "optional": optional}
        try:
            case["result"] = lookup(SimpleNamespace(hparams=hparams), keys, optional)
        except Exception as exc:
            case["error"] = str(exc)
        results.append(case)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"generated {len(results)} cases from b13726 find_hparam ({len(hand_cases())} hand, 64 seeds)")


if __name__ == "__main__":
    main()
