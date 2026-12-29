#!/usr/bin/env python3
"""Execute b13726 ModelBase/TextModel filter_tensors on varied names."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
classes = {node.name: node for node in tree.body
           if isinstance(node, ast.ClassDef) and node.name in ("ModelBase", "TextModel")}
base_method = next(node for node in classes["ModelBase"].body
                   if isinstance(node, ast.FunctionDef) and node.name == "filter_tensors")
text_method = next(node for node in classes["TextModel"].body
                   if isinstance(node, ast.FunctionDef) and node.name == "filter_tensors")
for method in (base_method, text_method):
    method.returns = None
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    if method.args.vararg:
        method.args.vararg.annotation = None
    if method.args.kwarg:
        method.args.kwarg.annotation = None

base_class = ast.ClassDef(name="ProbeBase", bases=[], keywords=[], body=[base_method], decorator_list=[])
text_class = ast.ClassDef(name="ProbeText", bases=[ast.Name(id="ProbeBase", ctx=ast.Load())],
                          keywords=[], body=[text_method], decorator_list=[])
module = ast.Module(body=[base_class, text_class], type_ignores=[])
namespace = {}
exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
filter_tensors = namespace["ProbeText"].filter_tensors

excluded = ["mlp", "vit.", "vpm.", "siglip2.", "conformer.", "connector.",
            "merger.", "resampler.", "sound_encoder.", "sound_projection.",
            "speech_embeddings.", "visual.", "vision.", "audio.", "talker.",
            "vision_", "audio_", "token2wav.", "code2wav.", "projector.",
            "pre_mm_projector_norm", "image_newline", "view_seperator",
            "patch_embed", "patch_embedding", "patch_merger.", "patch_merge_mlp."]
hand = ["model.layers.0.self_attn.q_proj.weight", "layers.0.mlp.gate_proj.weight",
        "model.mlp.gate_proj.weight", "language_model.layers.0.weight",
        "model.language_model.layers.0.e_score_correction_bias", "e_score_correction_bias",
        "language_model.language_model.weight", "myvisual.weight", "myvision.weight",
        "myaudio.weight", "mytalker.weight", "revision_weight", "not_audio_thing",
        "MLP.gate.weight", "encoder.layer.0.attention.self.query.weight"]
for marker in excluded:
    hand.extend([marker + "weight", "model." + marker + "weight", "x." + marker + "weight"])

cases = [("hand", name) for name in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(64):
        stem = "".join(rng.choice("abcXYZ012._") for _ in range(rng.randrange(0, 28)))
        marker = rng.choice(excluded + ["layers.", "self_attn.", "language_model.",
                                        "e_score_correction_bias", "weight", "visual", "audio"])
        name = rng.choice([stem + marker, marker + stem, "model." + stem + marker,
                           "language_model." + stem + marker,
                           stem + "e_score_correction_bias." + marker])
        cases.append((f"seed-{seed}", name))

out = []
sentinel = object()
for source, name in cases:
    result = filter_tensors((name, sentinel))
    out.append({"source": source, "input": name,
                "expected": None if result is None else result[0]})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
print(f"generated {len(out)} TextModel tensor-filter cases from b13726")
