#!/usr/bin/env python3
"""Generate HF safetensors indexing cases with b13726's ModelBase method."""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import random
import struct
from pathlib import Path
from typing import Any, Callable, ContextManager, cast

import gguf
from gguf.utility import SafetensorsLocal


class LazyTorchTensor:
    @staticmethod
    def from_local_tensor(value):
        return value


class Logger:
    def info(self, *_args, **_kwargs):
        pass


def reference_index_method(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    model_base = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
    method = next(n for n in model_base.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "index_local_tensors")
    get_parts = next(n for n in model_base.body
                     if isinstance(n, ast.FunctionDef)
                     and n.name == "get_model_part_names")
    get_parts.decorator_list = []
    env = {"Any": Any, "Callable": Callable, "ContextManager": ContextManager,
           "Tensor": object, "Path": Path, "cast": cast,
           "ModelBase": None, "gguf": gguf, "Logger": Logger,
           "logger": Logger(), "LazyTorchTensor": LazyTorchTensor,
           "contextlib": contextlib, "os": os, "json": json}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[get_parts], type_ignores=[])),
                 "base.py", "exec"), env)
    env["ModelBase"] = type("ModelBase", (),
                            {"get_model_part_names": staticmethod(env[get_parts.name])})
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 "base.py", "exec"), env)
    return env[method.name]


def write_safetensors(path: Path, tensor_names: list[str]) -> None:
    header = {}
    offset = 0
    payload = bytearray()
    dtypes = [("U8", 1), ("I8", 1), ("BOOL", 1), ("F8_E4M3", 1),
              ("F16", 2), ("BF16", 2), ("I16", 2), ("F32", 4),
              ("I32", 4), ("F64", 8), ("I64", 8)]
    shapes = [[], [1], [2], [1, 2], [2, 2], [1, 2, 1]]
    for name in tensor_names:
        key = sum((index + 1) * ord(char) for index, char in enumerate(name))
        dtype, width = dtypes[key % len(dtypes)]
        shape = shapes[(key // len(dtypes)) % len(shapes)]
        elements = 1
        for dimension in shape:
            elements *= dimension
        size = elements * width
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, offset + size]}
        payload.extend((key + index) % 256 for index in range(size))
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def fixed_cases():
    return [
        ("empty", "model", False, {}, None),
        ("single-flat", "model", False, {"model.safetensors": ["w"]}, None),
        ("single-mistral", "consolidated", True,
         {"consolidated.00.safetensors": ["w", "b"]}, None),
        ("two-flat-parts", "model", False,
         {"model-00001-of-00002.safetensors": ["a"],
          "model-00002-of-00002.safetensors": ["b"]}, None),
        ("index-valid", "model", False,
         {"model-00001-of-00002.safetensors": ["a"],
          "model-00002-of-00002.safetensors": ["b"]},
         {"weight_map": {"a": "model-00001-of-00002.safetensors",
                          "b": "model-00002-of-00002.safetensors"}}),
        ("index-reorders-and-deduplicates-shards", "model", False,
         {"model-a.safetensors": ["a"], "model-b.safetensors": ["b"]},
         {"weight_map": {"b": "model-b.safetensors", "a": "model-a.safetensors"}}),
        ("index-extra-tensor", "model", False,
         {"model-1.safetensors": ["a", "extra"]},
         {"weight_map": {"a": "model-1.safetensors"}}),
        ("index-missing-tensor", "model", False,
         {"model-1.safetensors": ["a"]},
         {"weight_map": {"a": "model-1.safetensors", "missing": "model-1.safetensors"}}),
        ("index-wrong-map-type", "model", False,
         {"model-1.safetensors": ["a"]}, {"weight_map": []}),
        ("duplicate-across-parts", "model", False,
         {"model-1.safetensors": ["dup"], "model-2.safetensors": ["dup"]}, None),
        ("mistral-ignores-index", "consolidated", True,
         {"consolidated.00.safetensors": ["a"]}, {"weight_map": {"wrong": "missing.safetensors"}}),
        ("index-empty-map", "model", False,
         {"model-1.safetensors": ["a"]}, {"weight_map": {}}),
    ]


def random_cases():
    result = []
    for seed in range(32):
        rng = random.Random(seed)
        for case_id in range(12):
            prefix = rng.choice(["model", "consolidated", "weights"])
            mistral = rng.random() < 0.15
            count = rng.randrange(0, 5)
            files = {}
            weight_map = {}
            names = [f"tensor-{seed}-{case_id}-{i}" for i in range(rng.randrange(0, 9))]
            for part_id in range(count):
                filename = f"{prefix}-{part_id:05d}.safetensors"
                part_names = [name for name in names if rng.random() < 0.5]
                files[filename] = part_names
                for name in part_names:
                    weight_map[name] = filename
            index = None if mistral or rng.random() < 0.5 else {"weight_map": weight_map}
            result.append((f"seed-{seed}-case-{case_id}", prefix, mistral, files, index))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    if args.output.exists():
        import shutil
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    index = reference_index_method(args.source)
    cases = fixed_cases() + random_cases()
    results = []
    for case_id, (name, prefix, mistral, files, weight_map) in enumerate(cases):
        directory = args.output / f"case-{case_id:04d}"
        directory.mkdir()
        for filename, tensor_names in files.items():
            write_safetensors(directory / filename, tensor_names)
        if weight_map is not None:
            (directory / f"{prefix}.safetensors.index.json").write_text(
                json.dumps(weight_map), encoding="utf-8")
        self = type("Model", (), {})()
        self.dir_model = directory
        self.is_mistral_format = mistral
        self.lazy = True
        self._source_tensor_names = {}
        self.filter_tensors = lambda item: item
        case = {"name": name, "directory": directory.name, "prefix": prefix,
                "mistral": mistral}
        try:
            tensors = index(self, prefix)
            case["tensor_names"] = sorted(tensors)
            case["tensor_order"] = list(tensors)
            case["tensor_data"] = [
                {"name": tensor_name,
                 "dtype": tensors[tensor_name]().dtype,
                 "shape": list(tensors[tensor_name]().shape),
                 "bytes_hex": tensors[tensor_name]().mmap_bytes().tobytes().hex()}
                for tensor_name in tensors
            ]
            case["source_names"] = sorted(self._source_tensor_names.items())
        except Exception as exc:
            case["error"] = str(exc)
        results.append(case)
    (args.output / "index-cases.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"generated {len(results)} safetensors index cases through b13726 source")


if __name__ == "__main__":
    main()
