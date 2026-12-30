#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel.__init__ with a recording parent."""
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
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "XLMRobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "__init__"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
if method.args.vararg is not None:
    method.args.vararg.annotation = None
if method.args.kwarg is not None:
    method.args.kwarg.annotation = None
method.returns = None
base = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[
        ast.FunctionDef(name="__init__",
                        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                           vararg=ast.arg(arg="args"), kwonlyargs=[],
                                           kw_defaults=[], kwarg=ast.arg(arg="kwargs"), defaults=[]),
                        body=[ast.Assign(targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                                              attr="hparams", ctx=ast.Store())],
                                         value=ast.Subscript(value=ast.Name(id="kwargs", ctx=ast.Load()),
                                                             slice=ast.Constant(value="hparams"), ctx=ast.Load()))],
                        decorator_list=[]),
        ast.FunctionDef(name="_xlmroberta_tokenizer_init",
                        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                           kwonlyargs=[], kw_defaults=[], defaults=[]),
                        body=[ast.Expr(value=ast.Call(
                            func=ast.Attribute(value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                                                   attr="trace", ctx=ast.Load()),
                                               attr="append", ctx=ast.Load()),
                            args=[ast.Constant(value="tokenizer-init")], keywords=[]))],
                        decorator_list=[])
    ], decorator_list=[])
xlmr = ast.ClassDef(name="ReferenceXLMRobertaModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
CURRENT = {}
load_calls = []
class ModelBase:
    @staticmethod
    def load_hparams(directory, mmproj):
        load_calls.append([str(directory), mmproj])
        return dict(CURRENT)
scope = {"gguf": gguf, "ModelBase": ModelBase}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, xlmr], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "supplied-empty", "provided": {}, "loaded": {"loaded": 1}},
    {"name": "no-adaptations", "provided": {"lora_adaptations": []}, "loaded": {}},
    {"name": "adaptations", "provided": {"lora_adaptations": ["retrieval", "classification"]},
     "loaded": {}},
    {"name": "load-when-none", "provided": None,
     "loaded": {"lora_adaptations": ["search"], "hidden_size": 32}},
]
for seed in range(64):
    rng = random.Random(seed)
    provided = None if rng.random() < .25 else {"other": seed}
    if provided is not None and rng.random() < .65:
        provided["lora_adaptations"] = rng.choice([[], [f"task-{seed}"],
                                                   [f"task-{seed}-a", f"task-{seed}-b"]])
    cases.append({"name": f"seed-{seed}", "provided": provided,
                  "loaded": {"lora_adaptations": rng.choice([[], [f"loaded-{seed}"]]),
                             "num_hidden_layers": rng.randrange(0, 20)}})

def arch_name(value):
    if hasattr(value, "name"):
        return value.name
    return str(value)

for case in cases:
    trace = []
    CURRENT.clear()
    CURRENT.update(case["loaded"])
    before = len(load_calls)
    model = object.__new__(scope["ReferenceXLMRobertaModel"])
    model.trace = trace
    model.model_arch = gguf.MODEL_ARCH.BERT
    model._lora_names = []
    kwargs = {} if case["provided"] is None else {"hparams": case["provided"]}
    model.__init__("model-dir", "ftype", "out.gguf", **kwargs)
    case["expected"] = {"hparams": model.hparams,
                         "arch": arch_name(model.model_arch),
                         "lora_names": list(model._lora_names),
                         "load_called": len(load_calls) > before,
                         "trace": trace}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa init cases from b13726")
