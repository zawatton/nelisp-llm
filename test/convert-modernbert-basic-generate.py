#!/usr/bin/env python3
"""Execute b13726 ModernBertModel.set_vocab and filter_tensors methods."""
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
                 body=[method(BERT_SOURCE, "ModernBertModel", "set_vocab"),
                       method(BERT_SOURCE, "ModernBertModel", "filter_tensors")],
                 decorator_list=[]),
]
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(BERT_SOURCE), "exec"), scope)

cases = [{"name": "vocab", "action": "vocab"}]
names = ["model.embeddings.word_embeddings.weight", "embeddings.position_ids",
         "model.pooler.dense.weight", "model.pooler.dense.gamma", "model.pooler.dense.beta",
         "model.cls.predictions.decoder.weight", "model.cls.seq_relationship.weight",
         "model.visual.encoder.weight", "model.audio.proj.weight"]
cases.extend({"name": f"hand-{i}", "action": "filter", "tensor_name": name,
              "generator": f"gen-{i}"} for i, name in enumerate(names))
prefixes = ["", "model.", "module.model.", "bert.model.", "decoder.model."]
bodies = ["embeddings.word_embeddings.weight", "embeddings.position_ids", "pooler.dense.weight",
          "pooler.dense.gamma", "pooler.dense.beta", "cls.predictions.bias",
          "cls.seq_relationship.weight", "visual.proj.weight", "encoder.layer.0.dense.weight"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}", "action": "filter",
                      "tensor_name": rng.choice(prefixes) + rng.choice(bodies),
                      "generator": f"g{rng.randrange(8)}"})

for case in cases:
    if case["action"] == "vocab":
        calls = []
        class Writer:
            def __getattr__(self, name):
                return lambda *args: calls.append([name, *args])
        model = scope["ReferenceModernBertModel"]()
        model.gguf_writer = Writer()
        model._set_vocab_gpt2 = lambda: calls.append(["set_vocab_gpt2"])
        model.set_vocab()
        case["expected_operations"] = calls
    else:
        result = scope["ReferenceModernBertModel"].filter_tensors(
            (case["tensor_name"], case["generator"]))
        case["expected"] = list(result) if result is not None else None

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT vocabulary/filter cases from b13726")
