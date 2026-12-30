#!/usr/bin/env python3
"""Execute b13726 BertModel.generate_extra_tensors dense projection branch."""
import ast
import copy
import json
import random
import sys
import tempfile
import types
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "generate_extra_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceBase", bases=[], keywords=[],
                    body=[ast.Pass()], decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
CURRENT = {"weight": []}
torch_mod = types.ModuleType("safetensors.torch")
torch_mod.load_file = lambda _path: {"linear.weight": CURRENT["weight"]}
safe_mod = types.ModuleType("safetensors")
safe_mod.torch = torch_mod
sys.modules["safetensors"] = safe_mod
sys.modules["safetensors.torch"] = torch_mod
scope = {"gguf": gguf, "json": json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, bert], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "not-sentence-transformers", "modules": False, "arch": "BERT", "directory": True,
     "config": {"bias": False, "activation_function": "torch.nn.Identity", "out_features": 8}},
    {"name": "not-bert", "modules": True, "arch": "MODERN_BERT", "directory": True,
     "config": {"bias": False, "activation_function": "torch.nn.Identity", "out_features": 8}},
    {"name": "directory-missing", "modules": True, "arch": "BERT", "directory": False,
     "config": {"bias": True, "activation_function": "bad"}},
    {"name": "valid-identity", "modules": True, "arch": "BERT", "directory": True,
     "config": {"bias": False, "activation_function": "torch.nn.Identity", "out_features": 16},
     "weight": [[3]]},
    {"name": "valid-identity-module", "modules": True, "arch": "BERT", "directory": True,
     "config": {"bias": False, "activation_function": "torch.nn.modules.linear.Identity", "out_features": 4},
     "weight": [[4]]},
]
for seed in range(64):
    rng = random.Random(seed)
    cases.append({"name": f"seed-{seed}", "modules": rng.choice([True, False]),
                  "arch": rng.choice(["BERT", "OTHER"]), "directory": rng.choice([True, False]),
                  "config": {"bias": rng.choice([False, True, None]),
                             "activation_function": rng.choice(["torch.nn.Identity", "torch.nn.modules.linear.Identity", "gelu"]),
                             "out_features": rng.randrange(1, 2049)},
                  "weight": [[seed, seed + 1], [seed + 2, seed + 3]]})

with tempfile.TemporaryDirectory(prefix="bert-dense-") as root:
    for index, case in enumerate(cases):
        model_dir = Path(root) / str(index)
        model_dir.mkdir(parents=True)
        dense = model_dir / "2_Dense"
        if case["directory"]:
            dense.mkdir()
            (dense / "config.json").write_text(json.dumps(case["config"]), encoding="utf-8")
            (dense / "model.safetensors").write_bytes(b"fixture")
        calls = []
        model = scope["ReferenceBertModel"]()
        model.dir_model = model_dir
        model.sentence_transformers_dense_modules = case["modules"]
        model.model_arch = gguf.MODEL_ARCH.BERT if case["arch"] == "BERT" else gguf.MODEL_ARCH.MODERN_BERT
        model.gguf_writer = types.SimpleNamespace(add_embedding_length_out=lambda n: calls.append(["add_embedding_length_out", n]))
        model.format_tensor_name = lambda key: gguf.TENSOR_NAMES[key]
        CURRENT["weight"] = case.get("weight", [[index]])
        try:
            generated = list(model.generate_extra_tensors())
            case["expected_operations"] = calls
            case["expected_tensors"] = [[name, value] for name, value in generated]
        except NotImplementedError as error:
            case["expected_error"] = str(error)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BERT dense extra-tensor cases from b13726")
