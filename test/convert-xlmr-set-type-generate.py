#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel.set_type with ModelBase."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

BERT_SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
BASE_SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])

def method(source, class_name, method_name):
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

base = ast.ClassDef(name="ReferenceBase", bases=[], keywords=[],
                    body=[method(BASE_SOURCE, "ModelBase", "set_type")], decorator_list=[])
xlmr = ast.ClassDef(name="ReferenceXLMRobertaModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method(BERT_SOURCE, "XLMRobertaModel", "set_type")], decorator_list=[])
import sys as _sys
_sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, xlmr], type_ignores=[])),
              str(BERT_SOURCE), "exec"), scope)

cases = [{"name": "no-adapters", "names": []},
         {"name": "one-adapter", "names": ["retrieval"]},
         {"name": "three-adapters", "names": ["retrieval", "classification", "text-matching"]}]
for seed in range(64):
    rng = random.Random(seed)
    names = [f"adapter-{seed}-{i}" for i in range(rng.randrange(0, 8))]
    rng.shuffle(names)
    cases.append({"name": f"seed-{seed}", "names": names})

def normalize(value):
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    return value

for case in cases:
    calls = []
    class Writer:
        def __init__(self, target):
            self.target = target
        def __getattr__(self, method_name):
            return lambda *args: calls.append([self.target, method_name,
                                               *(normalize(arg) for arg in args)])
    model = scope["ReferenceXLMRobertaModel"]()
    model._lora_files = {name: Writer(name) for name in case["names"]}
    model.gguf_writer = Writer("model")
    model.set_type()
    case["expected"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa set_type cases from b13726")
