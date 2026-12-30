#!/usr/bin/env python3
"""Execute b13726 NomicBertModel.__init__ with BERT parent initialization."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))

def method(class_name, method_name):
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    if result.args.vararg:
        result.args.vararg.annotation = None
    if result.args.kwarg:
        result.args.kwarg.annotation = None
    result.returns = None
    return result

base_init = ast.FunctionDef(
    name="__init__",
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], vararg=ast.arg(arg="args"),
                       kwonlyargs=[], kw_defaults=[], kwarg=ast.arg(arg="kwargs"),
                       defaults=[]),
    body=[ast.Assign(targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                            attr="hparams", ctx=ast.Store())],
                     value=ast.Subscript(value=ast.Name(id="kwargs", ctx=ast.Load()),
                                         slice=ast.Constant(value="hparams"),
                                         ctx=ast.Load()))], decorator_list=[])
xlmr_flag = ast.FunctionDef(
    name="_is_tokenizer_xlmroberta",
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                       kw_defaults=[], defaults=[]),
    body=[ast.Return(value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                         attr="xlmr_flag", ctx=ast.Load()))],
    decorator_list=[])
classes = [
    ast.ClassDef(name="ReferenceBase", bases=[], keywords=[], body=[base_init], decorator_list=[]),
    ast.ClassDef(name="ReferenceBertModel",
                 bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                 body=[method("BertModel", "__init__"),
                       method("BertModel", "_xlmroberta_tokenizer_init")], decorator_list=[]),
    ast.ClassDef(name="ReferenceNomicBertModel",
                 bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                 body=[xlmr_flag, method("NomicBertModel", "__init__")], decorator_list=[]),
]
scope = {}
import gguf
scope["gguf"] = gguf
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(SOURCE), "exec"), scope)

def valid_case(moe=False, positions=8192, trained=2048, xlmr=False):
    return {
        "moe_every_n_layers": 2 if moe else 0,
        "n_positions": positions,
        "max_trained_positions": trained,
        "activation_function": "gelu" if moe else "swiglu",
        "causal": False,
        "qkv_proj_bias": moe,
        "mlp_fc1_bias": moe,
        "mlp_fc2_bias": moe,
        "prenorm": False,
        "rotary_emb_fraction": 1.0,
        "rotary_emb_interleaved": False,
        "rotary_emb_scale_base": None,
        "pad_token_id": 1 if xlmr else None,
        "max_position_embeddings": 514,
    }

cases = [
    {"name": "dense-8192", "hparams": valid_case(), "xlmr": False},
    {"name": "dense-2048", "hparams": valid_case(positions=2048), "xlmr": False},
    {"name": "moe-xlmroberta", "hparams": valid_case(True, xlmr=True), "xlmr": True},
    {"name": "invalid-position", "hparams": valid_case(positions=4096), "xlmr": False},
    {"name": "invalid-trained-position", "hparams": valid_case(trained=4096), "xlmr": False},
]
assert_fields = [
    ("activation_function", "wrong"), ("causal", True), ("qkv_proj_bias", True),
    ("mlp_fc1_bias", True), ("mlp_fc2_bias", True), ("prenorm", True),
    ("rotary_emb_fraction", .5), ("rotary_emb_interleaved", True),
    ("rotary_emb_scale_base", 10000.0),
]
for key, value in assert_fields:
    hparams = valid_case()
    hparams[key] = value
    cases.append({"name": f"bad-{key}", "hparams": hparams, "xlmr": False})

for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        moe = rng.choice([False, True])
        positions = rng.choice([2048, 8192])
        xlmr = rng.choice([False, True])
        hparams = valid_case(moe=moe, positions=positions, xlmr=xlmr)
        if rng.random() < .22:
            key, value = rng.choice(assert_fields)
            hparams[key] = value
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hparams, "xlmr": xlmr})

for case in cases:
    hparams = copy.deepcopy(case["hparams"])
    instance = scope["ReferenceNomicBertModel"].__new__(scope["ReferenceNomicBertModel"])
    instance.xlmr_flag = case["xlmr"]
    try:
        instance.__init__(None, None, None, hparams=hparams)
        case["expected_error"] = None
    except Exception as error:
        case["expected_error"] = str(error)
    case["expected_is_moe"] = getattr(instance, "is_moe", None)
    arch = getattr(instance, "model_arch", None)
    case["expected_architecture"] = getattr(arch, "name", None)
    case["expected_position_offset"] = getattr(instance, "_position_offset", None)
    case["expected_hparams"] = hparams

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NomicBERT initializer cases from b13726 source")
