#!/usr/bin/env python3
"""Run the exact b13726 TextModel.set_gguf_parameters method on generated data."""
import ast
import enum
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
classes = {node.name: node for node in tree.body
           if isinstance(node, ast.ClassDef) and node.name in ("ModelBase", "TextModel")}
base_find = next(node for node in classes["ModelBase"].body
                 if isinstance(node, ast.FunctionDef) and node.name == "find_hparam")
method = next(node for node in classes["TextModel"].body
              if isinstance(node, ast.FunctionDef) and node.name == "set_gguf_parameters")
for node in (base_find, method):
    node.returns = None
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    if node.args.vararg:
        node.args.vararg.annotation = None
    if node.args.kwarg:
        node.args.kwarg.annotation = None
base_find.decorator_list = []

class Rope(enum.Enum):
    NONE = 0
    LINEAR = 1
    YARN = 2
    LONGROPE = 3

class Gating(enum.Enum):
    SIGMOID = 0
    SOFTMAX = 1
    SQRTSOFTPLUS = 2

class FileType(enum.Enum):
    MOSTLY_F16 = 0
    MOSTLY_BF16 = 1
    ALL_F32 = 2
    MOSTLY_Q8_0 = 3

class Writer:
    def __init__(self):
        self.calls = []
    def __getattr__(self, name):
        def record(*args):
            self.calls.append([name, [convert(arg) for arg in args]])
        return record

def convert(value):
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, (tuple, list)):
        return [convert(item) for item in value]
    return value

class Logger:
    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None

class Base:
    def __init__(self, **kwargs):
        self.hparams = kwargs["hparams"]

namespace = {"Base": Base, "logger": Logger(),
            "gguf": type("GGUF", (), {"RopeScalingType": Rope,
                                       "ExpertGatingFuncType": Gating})}
base_node = ast.ClassDef(name="ProbeBase", bases=[], keywords=[], body=[base_find], decorator_list=[])
probe_node = ast.ClassDef(name="Probe", bases=[ast.Name(id="ProbeBase", ctx=ast.Load())],
                          keywords=[], body=[method], decorator_list=[])
namespace["Base"] = namespace.get("Base", Base)
module = ast.Module(body=[base_node, probe_node], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def run(config, block_count, rope_parameters, file_type):
    probe = Probe()
    probe.hparams = config
    probe.block_count = block_count
    probe.rope_parameters = rope_parameters
    probe.ftype = FileType[file_type]
    probe.gguf_writer = Writer()
    probe.set_gguf_parameters()
    return probe.gguf_writer.calls

hand = [
    ({"num_hidden_layers": 2}, 2, {}, "ALL_F32"),
    ({"n_ctx": 4096, "n_embd": 256, "intermediate_size": 768,
      "n_head": 8, "n_kv_heads": 4}, 2, {}, "MOSTLY_F16"),
    ({"max_position_embeddings": 0, "hidden_size": 0}, 0, {}, "MOSTLY_BF16"),
    ({"is_causal": False}, 3, {}, "MOSTLY_F16"),
    ({"use_bidirectional_attention": True}, 4, {}, "MOSTLY_F16"),
    ({"rope_theta": 10000}, 2, {"rope_theta": 10000}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "linear", "factor": 2}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "linear"}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "yarn", "factor": 4,
             "original_max_position_embeddings": 2048, "truncate": 1,
             "extrapolation_factor": 2, "attention_factor": 3,
             "beta_fast": 32, "beta_slow": 1}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "yarn", "factor": 2,
             "original_max_position_embeddings": 4096, "attn_factor": 1.5}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "su"}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "longrope"}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "dynamic", "factor": 8}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "llama3", "factor": 8}, "MOSTLY_F16"),
    ({}, 2, {"rope_type": "unknown"}, "MOSTLY_F16"),
    ({}, 4, {"mrope_section": [1, 2]}, "MOSTLY_F16"),
    ({"no_rope_layers": [0, 0, 0, 1]}, 4, {}, "MOSTLY_F16"),
    ({"no_rope_layers": [3]}, 4, {}, "MOSTLY_F16"),
    ({"rms_norm_eps": 1e-5, "layer_norm_eps": 1e-6}, 2, {}, "MOSTLY_F16"),
    ({"num_experts": 8, "num_experts_per_tok": 2, "n_group": 4,
      "topk_group": 2}, 2, {}, "MOSTLY_F16"),
    ({"score_function": "sigmoid"}, 2, {}, "MOSTLY_F16"),
    ({"score_function": "softmax"}, 2, {}, "MOSTLY_F16"),
    ({"score_function": "sqrtsoftplus"}, 2, {}, "MOSTLY_F16"),
    ({"score_function": "other"}, 2, {}, "MOSTLY_F16"),
    ({"head_dim": 128}, 2, {}, "MOSTLY_Q8_0"),
]
cases = [("hand", *value) for value in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        aliases = ["max_position_embeddings", "n_ctx", "n_positions", "max_length",
                   "max_sequence_length", "model_max_length"]
        config = {}
        for key in rng.sample(aliases, rng.randrange(0, 4)):
            config[key] = rng.choice([None, 0, 128, 4096])
        for key in ("hidden_size", "n_embd", "dim", "intermediate_size", "n_inner",
                    "num_attention_heads", "num_key_value_heads", "rms_norm_eps",
                    "num_experts", "num_experts_per_tok", "head_dim"):
            if rng.random() < .22:
                config[key] = rng.choice([None, 0, 2, 16, 128, 1e-5])
        if rng.random() < .25:
            config[rng.choice(["is_causal", "use_bidirectional_attention"])] = rng.choice([True, False])
        if rng.random() < .2:
            config["no_rope_layers"] = rng.choice([[], [0], [1, 0], [2, 4]])
        rope = {}
        rope_type = rng.choice([None, "linear", "yarn", "su", "longrope", "dynamic", "llama3", "weird"])
        if rope_type is not None:
            rope["rope_type"] = rope_type
        if rng.random() < .7:
            rope["factor"] = rng.choice([None, .5, 2, 8])
        if rng.random() < .3:
            rope["original_max_position_embeddings"] = rng.choice([1024, 4096])
        if rng.random() < .2:
            rope["mrope_section"] = [rng.randrange(0, 8) for _ in range(rng.randrange(0, 6))]
        cases.append((f"seed-{seed}", config, rng.randrange(0, 8), rope,
                      rng.choice(["MOSTLY_F16", "MOSTLY_BF16", "ALL_F32", "MOSTLY_Q8_0"])))

out = []
for source, config, blocks, rope, file_type in cases:
    try:
        expected = {"ok": True, "calls": run(config, blocks, rope, file_type)}
    except Exception as error:
        expected = {"ok": False, "error": str(error)}
    out.append({"source": source, "input": {"hparams": config, "blocks": blocks,
                                               "rope": rope, "file_type": file_type},
                "expected": expected})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
print(f"generated {len(out)} set_gguf_parameters cases from b13726")
