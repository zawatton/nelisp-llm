#!/usr/bin/env python3
"""Execute b13726 MmprojModel vision/audio config selection methods."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "MmprojModel")
methods = []
for method_name in ("get_vision_config", "get_audio_config"):
    method = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
    methods.append(method)
model = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=methods,
                     decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "plain-vision-audio", "mistral": False, "hparams": {},
     "global": {"vision_config": {"width": 8}, "audio_config": {"hidden_size": 16}}},
    {"name": "mistral-vision-encoder", "mistral": True, "hparams": {},
     "global": {"vision_encoder": {"dim": 12}, "audio_config": {"hidden_size": 24}}},
    {"name": "whisper-selects-whisper", "mistral": False, "hparams": {"whisper_config": {}},
     "global": {"vision_config": None, "whisper_config": {"hidden_size": 32},
                "audio_config": {"hidden_size": 64}}},
    {"name": "missing-configs", "mistral": False, "hparams": {}, "global": {}},
]
rng = random.Random(43118)
for seed in range(512):
    global_config = {}
    for key in ("vision_config", "vision_encoder", "audio_config", "whisper_config"):
        if rng.randrange(2):
            global_config[key] = rng.choice([None, {}, {"hidden_size": seed + 1},
                                             {"depth": seed % 31 + 1, "nested": {"x": seed}}])
    hparams = {}
    if rng.randrange(2): hparams["whisper_config"] = rng.choice([None, {}, {"x": 1}])
    if rng.randrange(2): hparams["vision_config"] = {"unused": seed}
    cases.append({"name": f"seed-{seed}", "mistral": rng.choice([True, False]),
                  "hparams": hparams, "global": global_config})

for case in cases:
    instance = scope["ReferenceMmprojModel"]()
    instance.is_mistral_format = case["mistral"]
    instance.hparams = copy.deepcopy(case["hparams"])
    instance.global_config = copy.deepcopy(case["global"])
    case["expected"] = [instance.get_vision_config(), instance.get_audio_config()]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} MmprojModel config cases from b13726")
