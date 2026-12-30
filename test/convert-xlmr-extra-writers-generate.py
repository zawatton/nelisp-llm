#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel extra LoRA writer construction."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
BASE_SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "XLMRobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "generate_extra_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base_tree = ast.parse(BASE_SOURCE.read_text(encoding="utf-8"), filename=str(BASE_SOURCE))
base_class = next(node for node in base_tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "ModelBase")
prefix_method = copy.deepcopy(next(node for node in base_class.body
                                    if isinstance(node, ast.FunctionDef)
                                    and node.name == "add_prefix_to_filename"))
# Keep the classmethod descriptor so the source call binds as it does in b13726.
for argument in (*prefix_method.args.posonlyargs, *prefix_method.args.args,
                 *prefix_method.args.kwonlyargs):
    argument.annotation = None
prefix_method.returns = None
base = ast.ClassDef(name="ReferenceBase", bases=[], keywords=[], body=[
    prefix_method,
    ast.FunctionDef(name="generate_extra_tensors",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Return(value=ast.Tuple(elts=[], ctx=ast.Load()))],
                    decorator_list=[])
], decorator_list=[])
xlmr = ast.ClassDef(name="ReferenceXLMRobertaModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])

cases = [{"name": "no-adapters", "names": [], "arch": "BERT"},
         {"name": "bert-adapters", "names": ["retrieval", "classification"], "arch": "BERT"},
         {"name": "jina-adapter", "names": ["text-matching"], "arch": "JINA_BERT_V3"}]
for seed in range(64):
    rng = random.Random(seed)
    cases.append({"name": f"seed-{seed}",
                  "names": [f"task-{seed}-{index}" for index in range(rng.randrange(0, 6))],
                  "arch": rng.choice(["BERT", "JINA_BERT_V3"])})

for case in cases:
    constructions = []
    def writer_factory(fname, **kwargs):
        constructions.append([str(fname), kwargs["arch"], kwargs["endianess"],
                              kwargs["use_temp_file"], kwargs["dry_run"]])
        return object()
    scope = {"gguf": SimpleNamespace(
        GGUFWriter=writer_factory,
        MODEL_ARCH_NAMES={"BERT": "bert", "JINA_BERT_V3": "jina-bert-v3"})}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[base, xlmr], type_ignores=[])),
                  str(SOURCE), "exec"), scope)
    model = scope["ReferenceXLMRobertaModel"]()
    model._lora_names = case["names"]
    model._lora_files = {}
    model.model_arch = case["arch"]
    model.fname_out = Path("dir/model.gguf")
    model.endianess = "little"
    model.use_temp_file = True
    model.dry_run = False
    model.generate_extra_tensors()
    case["expected"] = constructions

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa extra-writer cases from b13726")
