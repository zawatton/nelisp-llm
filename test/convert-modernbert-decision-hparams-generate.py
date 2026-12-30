#!/usr/bin/env python3
"""Execute b13726 _load_decision_hparams with a stub encoder loader."""
import ast
import copy
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
method = copy.deepcopy(next(node for node in tree.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_load_decision_hparams"))
method.decorator_list = []
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None

CURRENT = {}
class ModelBase:
    @staticmethod
    def load_hparams(_path, _mmproj, guess=False):
        assert guess is False
        return dict(CURRENT)

scope = {"ModelBase": ModelBase, "logger": SimpleNamespace(info=lambda _message: None),
         "json": json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "laya-default", "encoder": {"num_hidden_layers": 2,
         "intermediate_size": 96, "hidden_size": 48},
          "decision": {"head_layers": 1}},
         {"name": "julia-head", "encoder": {"num_hidden_layers": 0,
          "intermediate_size": 12, "hidden_size": 9},
          "decision": {"head_layers": 3, "architecture": "JuliaDecisionModel"}}]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}",
                      "encoder": {"num_hidden_layers": rng.randrange(0, 25),
                                  "intermediate_size": rng.choice([1, 2, 4, 16, 48, 96, [3, 4]]),
                                  "hidden_size": rng.randrange(1, 1025),
                                  "extra": rng.choice([None, "x", trial])},
                      "decision": {"head_layers": rng.randrange(0, 8),
                                   "architecture": rng.choice(["LayaDecisionModel",
                                                                "JuliaDecisionModel", "other"])}})

with tempfile.TemporaryDirectory(prefix="modernbert-decision-") as root:
    for index, case in enumerate(cases):
        model_dir = Path(root) / str(index)
        (model_dir / "encoder").mkdir(parents=True)
        (model_dir / "encoder" / "config.json").write_text("{}", encoding="utf-8")
        is_julia = case["decision"].get("architecture") == "JuliaDecisionModel"
        filename = "julia_config.json" if is_julia else "rl_agent_config.json"
        (model_dir / filename).write_text(json.dumps(case["decision"]), encoding="utf-8")
        CURRENT.clear()
        CURRENT.update(case["encoder"])
        result = scope["_load_decision_hparams"](model_dir)
        case["expected"] = result

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT decision hparam cases from b13726")
