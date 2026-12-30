#!/usr/bin/env python3
"""Execute b13726 MmprojModel.__init__ with tiny config files and tensor-map stub."""
import ast
import copy
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))

def extract(class_name, method_name):
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == class_name)
    method = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
    return method

base = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[], body=[
    ast.FunctionDef(name="__init__", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self")], vararg=ast.arg(arg="args"), kwarg=ast.arg(arg="kwargs"),
        kwonlyargs=[], kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[]),
    extract("ModelBase", "find_hparam")
], decorator_list=[])
model = ast.ClassDef(name="ReferenceMmprojModel",
    bases=[ast.Name(id="ReferenceModelBase", ctx=ast.Load())], keywords=[], body=[
        extract("MmprojModel", "__init__"), extract("MmprojModel", "get_vision_config"),
        extract("MmprojModel", "get_audio_config")
    ], decorator_list=[])
scope = {"gguf": SimpleNamespace(MODEL_ARCH=SimpleNamespace(MMPROJ="MMPROJ"),
                                  get_tensor_name_map=lambda _arch, blocks: {"block_count": blocks}),
         "json": json, "copy": copy}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

def case(name, hparams, mistral=False, arch="MMPROJ", has_audio=False, has_vision=True,
         preprocessor=None, processor=None):
    directory = Path(tempfile.mkdtemp(prefix="mmproj-init-"))
    if preprocessor is not None:
        (directory / "preprocessor_config.json").write_text(json.dumps(preprocessor), encoding="utf-8")
    if processor is not None:
        (directory / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    return {"name": name, "hparams": hparams, "mistral": mistral, "arch": arch,
            "has_audio": has_audio, "has_vision": has_vision,
            "directory": str(directory)}

cases = [
    case("ordinary-nested-vision", {"hidden_size": 512, "text_config": {"hidden_size": 768},
         "vision_config": {"hidden_size": 1024, "num_hidden_layers": 24}},
         preprocessor={"image_mean": [0.5], "media_proc_cfg": {"image_std": [0.2]}}),
    case("audio-fallback", {"hidden_size": 128, "audio_config": {"hidden_size": 64,
         "num_hidden_layers": 12}}, has_audio=True, has_vision=False),
    case("mistral-param-json", {"dim": 256, "vision_encoder": {"dim": 64, "layers": 18},
         "audio_encoder": {"hidden_size": 80}, "vision_config": {"ignored": True}},
         mistral=True, has_audio=True, processor={"image_processor": {"image_size": 448}}),
    case("bad-model-arch", {"hidden_size": 128, "vision_config": {}}, arch="LLAMA"),
    case("missing-text-width", {"vision_config": {}}),
    case("missing-mistral-encoders", {"dim": 256}, mistral=True),
]
rng = random.Random(229518)
for seed in range(256):
    hparams = {"hidden_size": rng.choice([64, 128, 256, 512]),
               "n_embd": rng.choice([32, 96, 128]),
               "vision_config": rng.choice([None, {}, {"width": seed + 1,
                   "num_hidden_layers": seed % 24 + 1}, {"hidden_size": 64, "depth": 8}])}
    if rng.randrange(2): hparams["text_config"] = rng.choice([{}, {"hidden_size": 192},
                                                               {"n_embd": 160}])
    if rng.randrange(2): hparams["audio_config"] = rng.choice([None, {}, {"hidden_size": 80}])
    if rng.randrange(3) == 0: hparams["whisper_config"] = rng.choice([None, {}, {"hidden_size": 96}])
    if rng.randrange(2): hparams["num_hidden_layers"] = seed % 40 + 1
    cases.append(case(f"seed-{seed}", hparams, mistral=rng.choice([True, False]),
                      has_audio=rng.choice([True, False]), has_vision=rng.choice([True, False]),
                      preprocessor=rng.choice([None, {"image_mean": [0.5], "image_std": [0.2],
                          "media_proc_cfg": {"image_mean": [0.1]}}]),
                      processor=rng.choice([None, {"image_processor": {"size": {"shortest_edge": 224}}}])))

for item in cases:
    instance = scope["ReferenceMmprojModel"].__new__(scope["ReferenceMmprojModel"])
    instance.model_arch = item["arch"]
    instance.is_mistral_format = item["mistral"]
    instance.has_audio_encoder = item["has_audio"]
    instance.has_vision_encoder = item["has_vision"]
    instance.n_block_keys = ["n_layers", "num_hidden_layers", "n_layer", "num_layers", "depth",
                             "layers", "encoder_layers", "vt_num_hidden_layers"]
    instance.hparams = copy.deepcopy(item["hparams"])
    instance.dir_model = Path(item["directory"])
    try:
        instance.__init__()
        item["expected"] = {"hparams": instance.hparams,
            "n_embd_text": instance.n_embd_text, "global": instance.global_config,
            "vision": instance.hparams_vision, "audio": instance.hparams_audio,
            "block_count": instance.block_count, "preprocessor": instance.preprocessor_config}
    except Exception as error:
        item["expected_error"] = f"{type(error).__name__}: {error}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} MmprojModel initializer cases from b13726")
