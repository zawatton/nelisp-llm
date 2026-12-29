#!/usr/bin/env python3
"""Extract and execute b13726's constructor auto-filetype branch."""

from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path
from types import SimpleNamespace

import gguf


class Logger:
    def info(self, *_args, **_kwargs):
        pass


class Tensor:
    def __init__(self, dtype, rank):
        self.dtype = {"BF16": "bf16", "F16": "f16"}.get(dtype, dtype.lower())
        self.rank = rank

    def dim(self):
        return self.rank


def reference_auto_branch(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    model_base = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
    init = next(n for n in model_base.body
                if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    node = next(n for n in ast.walk(init)
                if isinstance(n, ast.If)
                and ast.get_source_segment((source / "src/conversion/base.py").read_text(), n)
                and "self.ftype == gguf.LlamaFileType.GUESSED" in
                    ast.get_source_segment((source / "src/conversion/base.py").read_text(), n).splitlines()[0])
    function = ast.FunctionDef(
        name="run", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[node], decorator_list=[])
    env = {"gguf": gguf,
           "torch": SimpleNamespace(bfloat16="bf16", float16="f16"),
           "logger": Logger()}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 "base.py", "exec"), env)
    return env["run"]


def hand_cases():
    cases = []
    dtypes = ["BF16", "F16", "F32", "F64"]
    ranks = [0, 1, 2, 3]
    for first_dtype in dtypes:
        for first_rank in ranks:
            for second_dtype in dtypes[:2]:
                cases.append((f"hand-{first_dtype}-{first_rank}-{second_dtype}",
                              [(first_dtype, first_rank), (second_dtype, 2)]))
    return cases


def random_cases():
    cases = []
    for seed in range(64):
        rng = random.Random(seed)
        for index in range(20):
            summaries = [(rng.choice(["BF16", "F16", "F32", "F64", "I8"]),
                          rng.randrange(0, 6))
                         for _ in range(rng.randrange(0, 10))]
            cases.append((f"seed-{seed}-case-{index}", summaries))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    run = reference_auto_branch(args.source)
    results = []
    for name, summaries in hand_cases() + random_cases():
        for file_type in ["GUESSED", "ALL_F32", "MOSTLY_F16"]:
            initial = getattr(gguf.LlamaFileType, file_type)
            self = SimpleNamespace(ftype=initial,
                                   get_tensors=lambda xs=summaries:
                                   [(str(index), Tensor(dtype, rank))
                                    for index, (dtype, rank) in enumerate(xs)])
            run(self)
            results.append({"name": f"{name}-{file_type}", "file_type": file_type,
                            "summaries": [[dtype, rank] for dtype, rank in summaries],
                            "result": self.ftype.name})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    print(f"generated {len(results)} auto output-type cases from b13726")


if __name__ == "__main__":
    main()
