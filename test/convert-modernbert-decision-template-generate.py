#!/usr/bin/env python3
"""Execute b13726 ModernBertDecisionModel._systemone_template."""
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
             if isinstance(node, ast.ClassDef) and node.name == "ModernBertDecisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_systemone_template"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
scope = {"json": json,
         "jinja_str_or_json": lambda name: "{{ " + name + " if " + name
         + " is string else " + name + " | tojson }}"}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "laya-default", "architecture": "LayaDecisionModel",
          "cls": "[CLS]", "sep": "[SEP]", "mask": "[MASK]"},
         {"name": "julia-special", "architecture": "JuliaDecisionModel",
          "cls": "<|cls|>", "sep": "<|sep|>", "mask": "<|mask|>"}]
tokens = ["[CLS]", "[SEP]", "[MASK]", "<s>", "</s>", "[C]", " CLS "]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}",
                      "architecture": rng.choice(["JuliaDecisionModel", "LayaDecisionModel", "other", None]),
                      "cls": rng.choice(tokens), "sep": rng.choice(tokens),
                      "mask": rng.choice(tokens)})

with __import__("tempfile").TemporaryDirectory(prefix="modernbert-template-") as root:
    for index, case in enumerate(cases):
        model_dir = Path(root) / str(index)
        (model_dir / "tokenizer").mkdir(parents=True)
        config = {"cls_token": case["cls"], "sep_token": case["sep"],
                  "mask_token": case["mask"]}
        (model_dir / "tokenizer" / "tokenizer_config.json").write_text(
            json.dumps(config), encoding="utf-8")
        model = SimpleNamespace(dir_model=model_dir,
                                hparams={"decision": {"architecture": case["architecture"]}})
        case["expected"] = scope["_systemone_template"](model)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT decision template cases from b13726")
