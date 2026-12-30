#!/usr/bin/env python3
"""Execute the b13726 BERT sequence-classifier filter and inherited chain."""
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

base_filter = method(BASE_SOURCE, "ModelBase", "filter_tensors")
text_filter = method(BASE_SOURCE, "TextModel", "filter_tensors")
bert_filter = method(BERT_SOURCE, "BertModel", "filter_tensors")
seq_filter = method(BERT_SOURCE, "BertForSequenceClassification", "filter_tensors")
classes = [
    ast.ClassDef(name="ModelBase", bases=[], keywords=[], body=[base_filter], decorator_list=[]),
    ast.ClassDef(name="TextModel", bases=[ast.Name(id="ModelBase", ctx=ast.Load())],
                 keywords=[], body=[text_filter], decorator_list=[]),
    ast.ClassDef(name="BertModel", bases=[ast.Name(id="TextModel", ctx=ast.Load())],
                 keywords=[], body=[bert_filter], decorator_list=[]),
    ast.ClassDef(name="BertForSequenceClassification",
                 bases=[ast.Name(id="BertModel", ctx=ast.Load())], keywords=[],
                 body=[seq_filter], decorator_list=[]),
]
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(BERT_SOURCE), "exec"), scope)
reference = scope["BertForSequenceClassification"].filter_tensors

names = [
    "pooler.dense.weight", "pooler.dense.bias", "bert.pooler.dense.weight",
    "bert.pooler.dense.gamma", "pooler.dense.pooler.dense.weight",
    "encoder.layer.0.pooler.dense.weight", "classifier.dense.weight",
    "classifier.dense.bias", "embeddings.position_ids", "pooler.dense.position_ids",
    "cls.predictions.decoder.weight", "cls.seq_relationship.weight",
    "model.pooler.dense.weight", "model.visual.pooler.dense.weight",
    "model.pooler.dense.audio.weight", "pooler.dense.e_score_correction_bias",
    "language_model.pooler.dense.weight", "pooler.dense.gamma", "pooler.dense.beta",
]
cases = [{"name": "hand-" + str(index), "tensor_name": name,
          "generator": f"gen-{index}"} for index, name in enumerate(names)]
prefixes = ["", "bert.", "model.", "module.", "distilbert."]
middles = ["pooler.dense", "pooler.dense.pooler.dense", "embeddings.position_ids",
           "cls.predictions.bias", "cls.seq_relationship.weight", "visual.pooler.dense",
           "audio.pooler.dense", "encoder.layer.1.output.dense"]
suffixes = ["", ".weight", ".bias", ".gamma", ".beta", ".e_score_correction_bias"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        name = rng.choice(prefixes) + rng.choice(middles) + rng.choice(suffixes)
        cases.append({"name": f"seed-{seed}-{trial}", "tensor_name": name,
                      "generator": f"g{rng.randrange(8)}"})

for case in cases:
    result = reference((case["tensor_name"], case["generator"]))
    case["expected"] = list(result) if result is not None else None

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BERT sequence-classifier filter cases from b13726 source")
