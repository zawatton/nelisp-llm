#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel LoRA metadata calls."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "XLMRobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="set_gguf_parameters",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Pass()], decorator_list=[])], decorator_list=[])
xlmr = ast.ClassDef(name="ReferenceXLMRobertaModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, xlmr], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "no-adapter-alpha-default", "names": [], "alpha": None, "instructions": None},
    {"name": "alpha-default", "names": ["query"], "alpha": None, "instructions": None},
    {"name": "alpha-zero", "names": ["query", "passage"], "alpha": 0,
     "instructions": {"query": "find", "passage": "read"}},
    {"name": "missing-prompt-assert", "names": ["query", "passage"], "alpha": 1.5,
     "instructions": {"query": "find"}},
]
for seed in range(64):
    rng = random.Random(seed)
    count = rng.randrange(0, 5)
    names = [f"task-{seed}-{i}" for i in range(count)]
    instructions = None
    if rng.random() < .65:
        instructions = {name: rng.choice(["", "prefix", f"prompt-{seed}-{i}"])
                        for i, name in enumerate(names[:rng.randrange(0, count + 1)])}
    cases.append({"name": f"seed-{seed}", "names": names,
                  "alpha": rng.choice([None, 0.0, 0.5, 1, 2.5]),
                  "instructions": instructions})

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
    model.gguf_writer = Writer("model")
    model._lora_names = list(case["names"])
    model._lora_files = {name: Writer(name) for name in case["names"]}
    model.hparams = {"lora_alpha": case["alpha"]}
    if case["instructions"] is not None:
        model.hparams["task_instructions"] = case["instructions"]
    try:
        model.set_gguf_parameters()
        case["expected"] = calls
    except AssertionError:
        case["expected_error"] = "AssertionError"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa LoRA metadata cases from b13726")
