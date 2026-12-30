#!/usr/bin/env python3
"""Execute b13726 MmprojModel.prepare_metadata with filesystem path cases."""
import ast
import copy
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "MmprojModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "prepare_metadata"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[], body=[
    ast.FunctionDef(name="prepare_metadata", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self"), ast.arg(arg="vocab_only")], kwonlyargs=[],
        kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceMmprojModel",
                     bases=[ast.Name(id="ReferenceModelBase", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

def make_case(name, directory, ftype, model, base_name, finetune, version, template):
    root = Path(tempfile.mkdtemp(prefix="mmproj-filename-"))
    fname = root if directory else root / template
    return {"name": name, "directory": directory, "fname": str(fname), "ftype": ftype,
            "model": model, "base": base_name, "finetune": finetune,
            "version": version}

cases = [
    make_case("directory-full-metadata", True, "MOSTLY_F16", "Qwen / Vision", "Qwen Base",
              "Instruct", "v2", "unused"),
    make_case("file-template", False, "MOSTLY_Q8_0", "ignored", None, None, None,
              "projector-{ftype}.{OUTTYPE}.gguf"),
    make_case("file-no-template", False, "F32", "ignored", None, None, None,
              "projector.gguf"),
    make_case("directory-default-name", True, "MOSTLY_BF16", None, None, None, None, "unused"),
]
rng = random.Random(85112)
for seed in range(256):
    directory = rng.choice([True, False])
    ftype = rng.choice(["MOSTLY_F16", "MOSTLY_BF16", "MOSTLY_Q8_0", "Q4_0", "F32"])
    template = rng.choice(["model.gguf", "model-{outtype}.gguf", "mm-{0}.gguf",
                           "{FTYPE}-{ftype}.{gguf_type}.gguf", "{{literal}}-{outtype}.gguf"])
    cases.append(make_case(f"seed-{seed}", directory, ftype,
                           rng.choice([None, "Qwen Model", "Vision Projector"]),
                           rng.choice([None, "Base Name"]), rng.choice([None, "Instruct"]),
                           rng.choice([None, "v1.2"]), template))

for case in cases:
    instance = scope["ReferenceMmprojModel"]()
    instance.ftype = SimpleNamespace(name=case["ftype"])
    instance.fname_out = Path(case["fname"])
    instance.metadata = SimpleNamespace(name=case["model"], basename=case["base"],
                                        finetune=case["finetune"], version=case["version"])
    try:
        instance.prepare_metadata(vocab_only=False)
        case["expected"] = str(instance.fname_out)
    except Exception as error:
        case["expected_error"] = f"{type(error).__name__}: {error}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} MmprojModel filename cases from b13726")
