#!/usr/bin/env python3
"""Execute b13726 decision filter through ModernBERT/BERT/TextModel."""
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

classes = [
    ast.ClassDef(name="ModelBase", bases=[], keywords=[],
                 body=[method(BASE_SOURCE, "ModelBase", "filter_tensors")], decorator_list=[]),
    ast.ClassDef(name="TextModel", bases=[ast.Name(id="ModelBase", ctx=ast.Load())],
                 keywords=[], body=[method(BASE_SOURCE, "TextModel", "filter_tensors")],
                 decorator_list=[]),
    ast.ClassDef(name="BertModel", bases=[ast.Name(id="TextModel", ctx=ast.Load())],
                 keywords=[], body=[method(BERT_SOURCE, "BertModel", "filter_tensors")],
                 decorator_list=[]),
    ast.ClassDef(name="ReferenceModernBertModel",
                 bases=[ast.Name(id="BertModel", ctx=ast.Load())], keywords=[],
                 body=[method(BERT_SOURCE, "ModernBertModel", "filter_tensors")],
                 decorator_list=[]),
    ast.ClassDef(name="ReferenceModernBertDecisionModel",
                 bases=[ast.Name(id="ReferenceModernBertModel", ctx=ast.Load())], keywords=[],
                 body=[method(BERT_SOURCE, "ModernBertDecisionModel", "filter_tensors")],
                 decorator_list=[]),
]
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(BERT_SOURCE), "exec"), scope)

names = ["act_head.weight", "act_head.layers.0.weight", "temperature",
         "encoder.embeddings.word_embeddings.weight", "encoder.model.pooler.dense.weight",
         "encoder.bert.embeddings.word_embeddings.weight", "encoder.cls.predictions.bias",
         "encoder.model.visual.encoder.weight", "encoder.language_model.weight",
         "ordinary.weight"]
cases = [{"name": f"hand-{index}", "tensor_name": name, "generator": f"g{index}"}
         for index, name in enumerate(names)]
for seed in range(64):
    rng = random.Random(seed)
    prefixes = ["", "act_head.", "encoder.", "encoder.model.", "encoder.bert.",
                "encoder.module.", "encoder.model.encoder."]
    bodies = ["temperature", "layers.0.weight", "embeddings.position_ids",
              "pooler.dense.weight", "cls.predictions.bias", "visual.proj.weight",
              "audio.encoder.weight", "language_model.embed.weight",
              "mlp.experts.w1.weight", f"block.{seed}.attn.weight"]
    for trial in range(20):
        name = rng.choice(prefixes) + rng.choice(bodies)
        if rng.random() < .08:
            name = "temperature"
        cases.append({"name": f"seed-{seed}-{trial}", "tensor_name": name,
                      "generator": f"g{rng.randrange(8)}"})

for case in cases:
    result = scope["ReferenceModernBertDecisionModel"].filter_tensors(
        (case["tensor_name"], case["generator"]))
    case["expected"] = list(result) if result is not None else None

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT decision-filter cases from b13726")
