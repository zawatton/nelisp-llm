#!/usr/bin/env python3
"""Execute b13726 BloomModel.set_gguf_parameters for aliases and failures."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bloom.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BloomModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[ast.Pass()], decorator_list=[])
model = ast.ClassDef(name="ReferenceBloomModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "primary-keys", "hparams": {"hidden_size": 8, "n_head": 2, "seq_length": 16,
                                            "layer_norm_epsilon": 1e-5}, "block_count": 3, "file_type": 1},
    {"name": "alias-keys", "hparams": {"n_embed": 12, "num_attention_heads": 3,
                                         "layer_norm_epsilon": 1e-6}, "block_count": 4, "file_type": 2},
    {"name": "primary-none-alias-present", "hparams": {"hidden_size": None, "n_embed": 16,
                                                          "n_head": None, "num_attention_heads": 4,
                                                          "layer_norm_epsilon": 1e-5},
     "block_count": 2, "file_type": 0},
    {"name": "missing-layer-norm", "hparams": {"hidden_size": 8, "n_head": 2},
     "block_count": 1, "file_type": 0},
]
for seed in range(64):
    rng = random.Random(seed)
    hp = {"layer_norm_epsilon": rng.choice([1e-5, 1e-6, 0.0, 0.01])}
    embed_key = rng.choice(["hidden_size", "n_embed"])
    head_key = rng.choice(["n_head", "num_attention_heads"])
    hp[embed_key] = rng.randrange(1, 8193)
    hp[head_key] = rng.randrange(1, 128)
    if rng.choice([True, False]):
        hp["seq_length"] = rng.choice([1, 128, 2048, 8192])
    cases.append({"name": f"seed-{seed}", "hparams": hp,
                  "block_count": rng.randrange(1, 129), "file_type": rng.randrange(0, 4)})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    instance = scope["ReferenceBloomModel"]()
    instance.hparams = case["hparams"]
    instance.block_count = case["block_count"]
    instance.ftype = case["file_type"]
    instance.gguf_writer = Writer()
    try:
        instance.set_gguf_parameters()
        case["expected"] = calls
    except (AssertionError, KeyError) as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Bloom GGUF parameter cases from b13726")
