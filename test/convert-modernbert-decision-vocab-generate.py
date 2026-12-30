#!/usr/bin/env python3
"""Execute b13726 ModernBertDecisionModel.set_vocab."""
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

def method(class_name, method_name):
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

modern = ast.ClassDef(name="ReferenceModernBertModel", bases=[], keywords=[],
                      body=[method("ModernBertModel", "set_vocab")], decorator_list=[])
decision = ast.ClassDef(name="ReferenceModernBertDecisionModel",
                        bases=[ast.Name(id="ReferenceModernBertModel", ctx=ast.Load())],
                        keywords=[], body=[method("ModernBertDecisionModel", "set_vocab"),
                                           method("ModernBertDecisionModel", "_systemone_template")],
                        decorator_list=[])
scope = {"json": json,
         "jinja_str_or_json": lambda name: "{{ " + name + " if " + name
         + " is string else " + name + " | tojson }}"}
exec(compile(ast.fix_missing_locations(ast.Module(body=[modern, decision], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "laya", "architecture": "LayaDecisionModel",
          "config": {"cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]"}},
         {"name": "julia", "architecture": "JuliaDecisionModel",
          "config": {"cls_token": "<|cls|>", "sep_token": "<|sep|>", "mask_token": "<|mask|>"}}]
tokens = ["[CLS]", "[SEP]", "[MASK]", "<s>", "</s>", " ", "x\"y"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}",
                      "architecture": rng.choice(["JuliaDecisionModel", "LayaDecisionModel", "other", None]),
                      "config": {"cls_token": rng.choice(tokens), "sep_token": rng.choice(tokens),
                                 "mask_token": rng.choice(tokens)}})

with tempfile.TemporaryDirectory(prefix="modernbert-vocab-") as root:
    for index, case in enumerate(cases):
        model_dir = Path(root) / str(index)
        (model_dir / "tokenizer").mkdir(parents=True)
        (model_dir / "tokenizer" / "tokenizer_config.json").write_text(
            json.dumps(case["config"]), encoding="utf-8")
        calls = []
        class Writer:
            def __getattr__(self, name):
                return lambda *args: calls.append([name, *args])
        model = scope["ReferenceModernBertDecisionModel"]()
        model.gguf_writer = Writer()
        model.dir_model = model_dir
        model.hparams = {"decision": {"architecture": case["architecture"]}}
        model._set_vocab_gpt2 = lambda: calls.append(["set_vocab_gpt2"])
        model.set_vocab()
        case["expected_operations"] = calls
        case["dir_restored"] = model.dir_model == model_dir

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT decision vocabulary cases from b13726")
