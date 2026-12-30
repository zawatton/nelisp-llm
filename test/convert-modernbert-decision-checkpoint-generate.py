#!/usr/bin/env python3
"""Execute b13726 _is_decision_checkpoint against local file layouts."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
method = copy.deepcopy(next(node for node in tree.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_is_decision_checkpoint"))
method.decorator_list = []
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)

root = Path("/tmp/convert-modernbert-decision-checkpoints")
root.mkdir(parents=True, exist_ok=True)
cases = []
for index, (encoder, rl, julia) in enumerate([
    (False, False, False), (True, False, False), (False, True, False),
    (True, True, False), (True, False, True), (True, True, True),
]):
    cases.append({"name": f"hand-{index}", "encoder": encoder, "rl": rl, "julia": julia})
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}", "encoder": rng.choice([True, False]),
                      "rl": rng.choice([True, False]), "julia": rng.choice([True, False])})

for index, case in enumerate(cases):
    directory = root / str(index)
    if directory.exists():
        import shutil
        shutil.rmtree(directory)
    if case["encoder"]:
        (directory / "encoder").mkdir(parents=True)
        (directory / "encoder" / "config.json").write_text("{}", encoding="utf-8")
    else:
        directory.mkdir(parents=True)
    for key, filename in (("rl", "rl_agent_config.json"), ("julia", "julia_config.json")):
        if case[key]:
            (directory / filename).write_text("{}", encoding="utf-8")
    case["directory"] = str(directory)
    case["expected"] = scope["_is_decision_checkpoint"](directory)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT checkpoint-detection cases from b13726")
