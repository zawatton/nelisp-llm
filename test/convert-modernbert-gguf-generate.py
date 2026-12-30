#!/usr/bin/env python3
"""Execute b13726 ModernBertModel.set_gguf_parameters with a no-op parent."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "ModernBertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="set_gguf_parameters",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Pass()], decorator_list=[])], decorator_list=[])
modern = ast.ClassDef(name="ReferenceModernBertModel",
                      bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                      body=[method], decorator_list=[])
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, modern], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "defaults", "hparams": {"local_attention": 0, "vocab_size": 0}},
    {"name": "all-present", "hparams": {"local_attention": 128,
     "global_attn_every_n_layers": 3, "vocab_size": 50368,
     "hidden_activation": "gelu"}},
    {"name": "explicit-null-pattern", "hparams": {"local_attention": 32,
     "vocab_size": 128, "global_attn_every_n_layers": None}},
    {"name": "falsy-activation-values", "hparams": {"hidden_activation": "", "local_attention": 0,
     "vocab_size": 0}},
]
choices = [None, False, True, 0, 1, -2, 1.5, "", "gelu", "silu", [], [1, 2]]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        hparams = {}
        for key in ("local_attention", "global_attn_every_n_layers", "vocab_size",
                    "hidden_activation"):
            if key in ("local_attention", "vocab_size") or rng.random() < .78:
                hparams[key] = rng.choice(choices)
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hparams})

def normalize(value):
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *(normalize(arg) for arg in args)])
    model = scope["ReferenceModernBertModel"]()
    model.hparams = case["hparams"]
    model.gguf_writer = Writer()
    model.set_gguf_parameters()
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT metadata cases from b13726")
