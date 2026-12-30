#!/usr/bin/env python3
"""Execute b13726 Qwen3VLVisionModel.set_gguf_parameters against writer stubs."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/qwen3vl.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "Qwen3VLVisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceQwen3VLVisionModel",
                     bases=[ast.Name(id="ReferenceMmprojModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
gguf = type("GGUF", (), {"VisionProjectorType": type("VisionProjectorType", (),
                                                        {"QWEN3VL": "qwen3vl_merger"})})()
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "default-fields", "audio": False, "vision": {}, "global": {}, "deepstack": []},
    {"name": "audio-projector-omitted", "audio": True, "vision": {}, "global": {}, "deepstack": []},
    {"name": "no-vision-config", "audio": False, "vision": None, "global": {}, "deepstack": []},
    {"name": "merge-size-and-eps", "audio": False, "vision": {"spatial_merge_size": 2},
     "global": {"text_config": {"rms_norm_eps": 1e-5}}, "deepstack": [False, True]},
    {"name": "null-merge-size", "audio": False, "vision": {"spatial_merge_size": None},
     "global": {"text_config": {}}, "deepstack": [True]},
    {"name": "merge-size-string", "audio": False, "vision": {"spatial_merge_size": "3"},
     "global": {}, "deepstack": []},
    {"name": "null-text-config-error", "audio": False, "vision": {},
     "global": {"text_config": None}, "deepstack": []},
]
rng = random.Random(319407)
for seed in range(512):
    vision = rng.choice([None, {}, {"spatial_merge_size": None},
                         {"spatial_merge_size": rng.choice([0, 1, 2, 4, "3", 2.9])}])
    text = rng.choice([None, {}, {"rms_norm_eps": 1e-6}, {"rms_norm_eps": 1e-5},
                       {"rms_norm_eps": rng.choice([0.0, 1e-4, "eps"])}])
    cases.append({"name": f"seed-{seed}", "audio": rng.choice([True, False]),
                  "vision": vision, "global": ({} if text is None else {"text_config": text}),
                  "deepstack": rng.choice([[], [False], [True], [False, True]])})

for case in cases:
    instance = scope["ReferenceQwen3VLVisionModel"]()
    instance.has_audio_encoder = case["audio"]
    instance.hparams_vision = copy.deepcopy(case["vision"])
    instance.global_config = copy.deepcopy(case["global"])
    instance.is_deepstack_layers = copy.deepcopy(case["deepstack"])
    calls = []
    instance.gguf_writer = type("Writer", (), {"__getattr__": lambda _self, name:
        lambda *args: calls.append([name, *args])})()
    try:
        instance.set_gguf_parameters()
        case["expected"] = calls
    except Exception as error:
        case["expected_error"] = f"{type(error).__name__}: {error}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Qwen3VL vision GGUF cases from b13726")
