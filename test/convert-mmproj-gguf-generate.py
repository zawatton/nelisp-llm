#!/usr/bin/env python3
"""Execute b13726 MmprojModel.set_gguf_parameters with a recording writer."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))

def method(class_name, method_name):
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

methods = [method("MmprojModel", "set_gguf_parameters"),
           method("MmprojModel", "find_vparam"),
           method("MmprojModel", "find_aparam"),
           method("MmprojModel", "_find_param")]
klass = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=methods,
                     decorator_list=[])
scope = {"_MISTRAL_COMMON_DATASET_MEAN": [0.48145466, 0.4578275, 0.40821073],
         "_MISTRAL_COMMON_DATASET_STD": [0.26862954, 0.26130258, 0.27577711]}
exec(compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])),
              str(SOURCE), "exec"), scope)
scope["ReferenceMmprojModel"].n_block_keys = ["n_layers", "num_hidden_layers", "n_layer",
    "num_layers", "depth", "layers", "encoder_layers", "vt_num_hidden_layers"]

def config(rng, complete=True):
    hparams = {}
    choices = [("image_size", 448), ("patch_size", 14), ("hidden_size", 1024),
               ("intermediate_size", 4096), ("num_hidden_layers", 24),
               ("num_attention_heads", 16), ("hidden_size", 128),
               ("num_attention_heads", 8), ("depth", 32)]
    for key, value in choices:
        if complete or rng.randrange(2):
            hparams[key] = rng.choice([value, value + 1, None])
    return hparams

cases = [
    {"name": "vision-only", "vision_on": True, "audio_on": False,
     "vision": {"image_size": 448, "patch_size": 14, "hidden_size": 1024,
                "intermediate_size": 4096, "num_hidden_layers": 24, "num_attention_heads": 16},
     "audio": None, "mistral": False, "preprocessor": {"image_mean": [0.5], "image_std": [0.2]}},
    {"name": "audio-only", "vision_on": False, "audio_on": True, "vision": None,
     "audio": {"hidden_size": 128, "intermediate_size": 512, "num_hidden_layers": 12,
               "num_attention_heads": 4}, "mistral": False, "preprocessor": {}},
    {"name": "dual-mistral", "vision_on": True, "audio_on": True, "vision": {"image_size": 1,
     "patch_size": 2, "width": 3, "vt_intermediate_size": 4, "depth": 5,
     "heads": 6}, "audio": {"hidden_size": 7, "intermediate_size": 8,
     "encoder_layers": 9, "num_attention_heads": 10}, "mistral": True, "preprocessor": {}},
    {"name": "neither-encoder", "vision_on": False, "audio_on": False,
     "vision": None, "audio": None, "mistral": False, "preprocessor": {}},
]
rng = random.Random(177261)
for seed in range(512):
    vision_on = rng.choice([True, False])
    audio_on = rng.choice([True, False])
    cases.append({"name": f"seed-{seed}", "vision_on": vision_on, "audio_on": audio_on,
                  "vision": config(rng, rng.randrange(3) != 0) if vision_on else None,
                  "audio": config(rng, rng.randrange(3) != 0) if audio_on else None,
                  "mistral": rng.choice([True, False]),
                  "preprocessor": {"image_mean": rng.choice([[0.5, 0.4, 0.3], [0.1], None]),
                                   "image_std": rng.choice([[0.2, 0.2, 0.2], [1.0], None])}})

for case in cases:
    obj = scope["ReferenceMmprojModel"]()
    obj.ftype = "MOSTLY_F16"
    obj.has_vision_encoder = case["vision_on"]
    obj.has_audio_encoder = case["audio_on"]
    obj.hparams_vision = copy.deepcopy(case["vision"])
    obj.hparams_audio = copy.deepcopy(case["audio"])
    obj.n_embd_text = 256
    obj.is_mistral_format = case["mistral"]
    obj.preprocessor_config = copy.deepcopy(case["preprocessor"])
    calls = []
    obj.gguf_writer = type("Writer", (), {"__getattr__": lambda _self, name:
        lambda *args: calls.append([name, *args])})()
    try:
        obj.set_gguf_parameters()
        case["expected"] = calls
    except Exception as error:
        case["expected_error"] = f"{type(error).__name__}: {error}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} MmprojModel GGUF cases from b13726")
