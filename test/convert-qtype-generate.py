#!/usr/bin/env python3
"""Execute b13726 prepare_tensors with tiny arrays to record output dtypes."""

from __future__ import annotations

import argparse
import ast
import json
import random
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np


class Logger:
    def info(self, *_args, **_kwargs):
        pass

    def warning(self, *_args, **_kwargs):
        pass


class Tensor:
    dtype = "float32"

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.ndim = len(shape)

    def numpy(self):
        return np.zeros(self.shape, dtype=np.float32)


class Writer:
    def __init__(self):
        self.tensors = [{}]
        self.records = []

    def add_tensor(self, name, data, raw_dtype):
        self.records.append((name, raw_dtype.name, list(data.shape)))
        self.tensors[0][name] = SimpleNamespace(dtype=raw_dtype)


class Torch:
    float8_e4m3fn = object()
    float8_e5m2 = object()
    float16 = object()
    float32 = "float32"
    bfloat16 = object()


def reference_prepare(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "prepare_tensors")
    env = {"Any": object, "Tensor": Tensor, "gguf": gguf, "torch": Torch,
           "np": np, "chain": chain, "logger": Logger()}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 "base.py", "exec"), env)
    return env[method.name]


def input_cases():
    cases = []
    ftypes = ["ALL_F32", "MOSTLY_F16", "MOSTLY_BF16", "MOSTLY_Q8_0"]
    shapes = [[8], [2, 16], [1, 31], [1, 32], [2, 33], [3, 64],
              [1, 2, 32], [2, 2, 16], [2, 3, 64]]
    names = ["model.layers.0.mlp.up_proj.weight", "model.layers.2.attn_norm.weight",
             "token_embd", "output.weight", "other.norm.weight"]
    for ftype in ftypes:
        for shape in shapes:
            for name in names[:2]:
                cases.append((f"hand-{ftype}-{shape}-{name}", ftype, shape,
                              name, False, False, False))
    for file_type in ftypes:
        for force in (True, "F16", "Q8_0"):
            cases.append((f"forced-{file_type}-{force}", file_type, [2, 32],
                          "model.layers.0.mlp.up_proj.weight", force, True, True))
    for seed in range(32):
        rng = random.Random(seed)
        for index in range(16):
            shape = rng.choice(shapes)
            name = rng.choice(names)
            cases.append((f"seed-{seed}-case-{index}", rng.choice(ftypes), shape,
                          name, rng.choice([False, True, "F32", "F16", "BF16", "Q8_0"]),
                          rng.random() < 0.1, rng.random() < 0.1))
    return cases


def prepare_one(prepare, file_type, shape, name, forced_type, requires_f32, embedding):
    ftype = getattr(gguf.LlamaFileType, file_type)
    tensor = Tensor(shape)
    writer = Writer()
    model = SimpleNamespace(
        model_tensors={name: lambda: tensor}, hparams={}, dir_model=Path("."),
        ftype=ftype, _is_nvfp4=False, _is_mxfp4=False, _preserve_fp8=False,
        _fp8_e4m3_preserved=set(), _fp8_as_q8=False, _fp8_dequantized=set(),
        _source_tensor_names={}, _nvfp4_layer_algo={}, _nvfp4_global_algo=None,
        _prec_a4={}, tensor_map=SimpleNamespace(mapping={}), gguf_writer=writer,
        ple_only=False, no_ple=False, _q_buffer={}, _k_buffer={}, _v_buffer={},
        _q_bias_buffer={}, _k_bias_buffer={}, _v_bias_buffer={})
    model._is_nvfp4_compressed_tensors = lambda *_args: False
    model._prepare_kv_cache_scales = lambda: None
    model._prepare_fp8_e4m3_tensors = lambda: None
    model.dequant_model = lambda: None
    model.prepare_gate_up_fusion = lambda: None
    model.prepare_qkv_fusion = lambda: None
    model.generate_extra_tensors = lambda: ()
    model.get_tensors = lambda: [(name, tensor)]
    model.modify_tensors = lambda data, source_name, _bid: [(source_name, data)]
    force = (getattr(gguf.GGMLQuantizationType, forced_type)
             if isinstance(forced_type, str) else forced_type)
    model.tensor_force_quant = lambda *_args: force
    model._tensor_requires_f32 = lambda *_args: requires_f32
    model.match_model_tensor_name = lambda *_args: embedding
    prepare(model)
    return writer.records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    prepare = reference_prepare(args.source)
    results = []
    for name, file_type, shape, tensor_name, forced_type, requires_f32, embedding in input_cases():
        records = prepare_one(prepare, file_type, shape, tensor_name, forced_type,
                              requires_f32, embedding)
        results.append({"name": name, "file_type": file_type, "shape": shape,
                        "tensor_name": tensor_name, "requires_f32": requires_f32,
                        "forced_type": forced_type, "embedding": embedding,
                        "records": records})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    print(f"generated {len(results)} prepare_tensors dtype cases from b13726")


if __name__ == "__main__":
    main()
