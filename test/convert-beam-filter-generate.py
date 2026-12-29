#!/usr/bin/env python3
"""Execute the b13726 Beam/Text/ModelBase tensor filter chain."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

BASE = Path("/tmp/llama-ref/src/conversion/base.py")
BEAM = Path("/tmp/llama-ref/src/conversion/beam.py")
OUTPUT = Path(sys.argv[1])

def filter_method(path, class_name):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
                  and n.name == "filter_tensors")
    method = copy.deepcopy(method)
    method.returns = None
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.args.vararg = None if method.args.vararg is None else method.args.vararg
    return method

base_method = filter_method(BASE, "ModelBase")
text_method = filter_method(BASE, "TextModel")
beam_method = filter_method(BEAM, "BeamModel")
module = ast.fix_missing_locations(ast.Module(body=[
    ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[], body=[base_method],
                 decorator_list=[]),
    ast.ClassDef(name="ReferenceTextModel", bases=[ast.Name(id="ReferenceModelBase", ctx=ast.Load())],
                 keywords=[], body=[text_method], decorator_list=[]),
    ast.ClassDef(name="ReferenceBeamModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                 keywords=[], body=[beam_method], decorator_list=[]),
], type_ignores=[]))
scope = {}
exec(compile(module, str(BEAM), "exec"), scope)
filter_name = scope["ReferenceBeamModel"].filter_tensors

hand = [
    "model.layers.0.self_attn.gate_bias",
    "language_model.model.layers.0.self_attn.gate_bias",
    "model.layers.0.self_attn.gate_bias.weight",
    "model.layers.0.self_attn.gate_proj.bias",
    "model.layers.0.mlp.gate.e_score_correction_bias",
    "model.layers.0.mlp.gate.e_score_correction.bias",
    "model.vision_tower.blocks.0.weight",
    "model.layers.0.visual.proj.weight",
    "model.layers.0.language_model.self_attn.gate_bias",
    "language_model.model.layers.0.mlp.experts.0.up_proj.weight",
    "prefix.self_attn.gate_bias.suffix",
    "model.layers.0.self_attn.gate_bias.self_attn.gate_bias",
    "model.layers.0.audio_projection.weight",
    "model.layers.0.mlp.experts.0.e_score_correction_bias",
]
cases = [(f"hand-{i}", name) for i, name in enumerate(hand)]
prefixes = ["", "model.", "language_model.", "model.language_model.",
            "vision_tower.", "model.vision_tower.", "encoder.", "module."]
middle = ["layers.0", "layers.2", "decoder.layers.3", "vision_tower.blocks.0",
          "mlp.experts.1", "audio_projection", "connector", "text_model.layers.4"]
suffixes = ["self_attn.gate_bias", "self_attn.gate_proj.bias", "weight",
            "mlp.gate.e_score_correction_bias", "e_score_correction_bias",
            "visual.proj.weight", "q_proj.weight", "self_attn.gate_bias.weight"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(40):
        name = rng.choice(prefixes) + rng.choice(middle) + "." + rng.choice(suffixes)
        if rng.random() < 0.2:
            name += ".language_model." + rng.choice(suffixes)
        cases.append((f"seed-{seed}-{trial}", name))

results = []
marker = object()
for case_name, name in cases:
    filtered = filter_name((name, marker))
    results.append({"name": case_name, "tensor_name": name,
                    "expected": filtered[0] if filtered is not None else None})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(results)} Beam tensor filter cases from b13726 source")
