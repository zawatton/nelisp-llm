#!/usr/bin/env python3
"""Execute b13726 NomicBertModel.filter_tensors and inherited filters."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

BERT_SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
BASE_SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])

def method(source, class_name):
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == "filter_tensors"))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

classes = [
    ast.ClassDef(name="ModelBase", bases=[], keywords=[],
                 body=[method(BASE_SOURCE, "ModelBase")], decorator_list=[]),
    ast.ClassDef(name="TextModel", bases=[ast.Name(id="ModelBase", ctx=ast.Load())],
                 keywords=[], body=[method(BASE_SOURCE, "TextModel")], decorator_list=[]),
    ast.ClassDef(name="BertModel", bases=[ast.Name(id="TextModel", ctx=ast.Load())],
                 keywords=[], body=[method(BERT_SOURCE, "BertModel")], decorator_list=[]),
    ast.ClassDef(name="NomicBertModel", bases=[ast.Name(id="BertModel", ctx=ast.Load())],
                 keywords=[], body=[method(BERT_SOURCE, "NomicBertModel")], decorator_list=[]),
]
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(BERT_SOURCE), "exec"), scope)
reference = scope["NomicBertModel"].filter_tensors
names = ["mlp.experts.bias", "layers.0.mlp.experts.bias", "mlp.experts.bias.weight",
         "mlp.experts.gate.weight", "bert.mlp.experts.bias", "embeddings.position_ids",
         "pooler.dense.weight", "bert.pooler.dense.gamma", "cls.predictions.bias",
         "model.visual.mlp.experts.bias", "language_model.mlp.experts.bias",
         "expert.mlp.experts.bias.extra", "mlp.experts.biasless.weight"]
cases = [{"name": f"hand-{i}", "tensor_name": name, "generator": f"gen-{i}"}
         for i, name in enumerate(names)]
prefixes = ["", "bert.", "model.", "language_model.", "encoder."]
bodies = ["mlp.experts.bias", "mlp.experts.bias.weight", "mlp.experts.w1.weight",
          "pooler.dense.weight", "pooler.dense.beta", "cls.predictions.decoder.weight",
          "embeddings.position_ids", "visual.mlp.experts.bias", "audio.proj.weight"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}",
                      "tensor_name": rng.choice(prefixes) + rng.choice(bodies),
                      "generator": f"g{rng.randrange(8)}"})
for case in cases:
    result = reference((case["tensor_name"], case["generator"]))
    case["expected"] = list(result) if result is not None else None

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NomicBERT tensor-filter cases from b13726 source")
