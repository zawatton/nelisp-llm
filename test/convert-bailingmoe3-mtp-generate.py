#!/usr/bin/env python3
"""Execute b13726 MTP metadata filename handling and naming convention."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "prepare_metadata"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="prepare_metadata", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self"), ast.arg(arg="vocab_only")], kwonlyargs=[],
        kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf


class FakePath:
    def __init__(self, path, directory):
        self.path = path
        self.directory = directory

    def is_dir(self):
        return self.directory

    @property
    def parent(self):
        return FakePath(str(Path(self.path).parent), False)

    def __truediv__(self, child):
        return FakePath(str(Path(self.path) / child), False)


scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "directory-mtp", "dir": True, "mtp_only": True, "ftype": "MOSTLY_Q5_0",
          "path": "/models/export", "model": "model / a", "base": None, "finetune": " fine ",
          "version": "v 2"},
         {"name": "directory-not-mtp", "dir": True, "mtp_only": False, "ftype": "MOSTLY_F16",
          "path": "/models/export", "model": "model", "base": None, "finetune": None, "version": None},
         {"name": "file-mtp", "dir": False, "mtp_only": True, "ftype": "MOSTLY_Q8_0",
          "path": "/models/model.gguf", "model": "model", "base": "base", "finetune": None, "version": None},
         {"name": "untyped-directory", "dir": True, "mtp_only": True, "ftype": "F16",
          "path": "out", "model": None, "base": None, "finetune": None, "version": None}]
for seed in range(96):
    rng = random.Random(seed)
    pick = lambda: rng.choice([None, "", "  base / model  ", "alpha beta", "x/y", f"m{seed}"])
    cases.append({"name": f"seed-{seed}", "dir": rng.choice([True, False]),
                  "mtp_only": rng.choice([True, False]),
                  "ftype": rng.choice(["MOSTLY_F16", "MOSTLY_Q4_0", "MOSTLY_IQ2_XS", "F32"]),
                  "path": rng.choice(["/models/out", "out.gguf", "relative/dir"]),
                  "model": pick(), "base": pick(), "finetune": pick(), "version": pick()})

for case in cases:
    ftype_name = case["ftype"]
    output_type = ftype_name.partition("_")[2]
    case["expected_stem"] = gguf.naming_convention(case["model"], case["base"], case["finetune"],
        case["version"], size_label=None, output_type=output_type, model_type=None)
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.fname_out = FakePath(case["path"], case["dir"])
    instance.mtp_only = case["mtp_only"]
    instance.ftype = SimpleNamespace(name=ftype_name)
    instance.metadata = SimpleNamespace(name=case["model"], basename=case["base"],
                                        finetune=case["finetune"], version=case["version"])
    instance.prepare_metadata(vocab_only=False)
    case["expected_path"] = instance.fname_out.path

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 MTP filename cases from b13726")
