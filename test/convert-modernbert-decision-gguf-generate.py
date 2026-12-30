#!/usr/bin/env python3
"""Execute b13726 ModernBertDecisionModel.set_gguf_parameters."""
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
             if isinstance(node, ast.ClassDef) and node.name == "ModernBertDecisionModel")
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
decision = ast.ClassDef(name="ReferenceModernBertDecisionModel",
                        bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                        body=[method], decorator_list=[])
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, decision], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "empty-decision", "decision": {"head_layers": 0}},
    {"name": "temperature-list", "decision": {"head_layers": 2, "head_max_len": 48,
     "temperature": [0.1, 0.2, 0.3, 0.4]}},
    {"name": "option-keys", "decision": {"head_layers": 4,
     "temperature_by_options": {"choice:3-5": 0.7, "choice:11+": 0.8, "score:1-2+": 0.9}}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        decision_data = {"head_layers": rng.randrange(0, 9)}
        if rng.random() < .65:
            decision_data["head_max_len"] = rng.choice([0, 1, 16, 64, 256, 512])
        if rng.random() < .65:
            decision_data["temperature"] = [rng.choice([0.0, 0.1, 0.5, 1.0])
                                             for _ in range(rng.randrange(0, 6))]
        entries = []
        if rng.random() < .65:
            keys = ["choice:3-5", "choice:11+", "score:0-2", "noul:1+", f"k{trial}:{seed}-{trial}+"]
            rng.shuffle(keys)
            entries = [(key, rng.choice([0.0, 0.2, 0.7, 1.0]))
                       for key in keys[:rng.randrange(0, len(keys) + 1)]]
            decision_data["temperature_by_options"] = dict(entries)
        cases.append({"name": f"seed-{seed}-{trial}", "decision": decision_data,
                      "option_entries": entries})

def normalize(value):
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *(normalize(arg) for arg in args)])
    model = scope["ReferenceModernBertDecisionModel"]()
    model.hparams = {"decision": case["decision"]}
    model.gguf_writer = Writer()
    model.set_gguf_parameters()
    case["expected_operations"] = calls
    if "option_entries" not in case:
        case["option_entries"] = list(case["decision"].get("temperature_by_options", {}).items())

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT decision metadata cases from b13726")
