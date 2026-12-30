#!/usr/bin/env python3
"""Execute b13726 BertModel.filter_tensors model-local name rewrites."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "filter_tensors"))
method.decorator_list = []
method.returns = None
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.body[-1] = ast.Return(value=ast.Tuple(
    elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="gen", ctx=ast.Load())],
    ctx=ast.Load()))
module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_filter = scope["filter_tensors"]

names = [
    "bert.embeddings.word_embeddings.weight", "embeddings.word_embeddings.weight",
    "bert.encoder.layer.0.attention.output.LayerNorm.gamma",
    "encoder.layer.0.attention.output.LayerNorm.beta",
    "bert.embeddings.position_ids", "pooler.dense.weight", "pooler.dense.bias",
    "cls.predictions.decoder.weight", "cls.predictionsExtra.bias",
    "cls.seq_relationship.weight", "classifier.weight", "model.bert.encoder.weight",
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        prefix = rng.choice(["", "bert.", "roberta.", "model.", "model.bert."])
        body = rng.choice([
            "embeddings.word_embeddings.weight", "encoder.layer.0.attention.gamma",
            "encoder.layer.2.output.beta", "embeddings.position_ids",
            "pooler.dense.weight", "pooler.dense.bias", "cls.predictions.bias",
            "cls.seq_relationship.weight", "classifier.weight", "encoder.layer.4.weight",
            "encoder.layer.1.bias", "embeddings.LayerNorm.gamma",
        ])
        names.append(prefix + body)

cases = []
for index, name in enumerate(names):
    result = reference_filter(None, (name, object()))
    cases.append({"name": f"case-{index}", "tensor_name": name,
                  "expected_name": None if result is None else result[0]})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BERT filter cases from b13726 source")
