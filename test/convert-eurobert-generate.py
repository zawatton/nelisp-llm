#!/usr/bin/env python3
"""Execute the b13726 EuroBertModel vocabulary, metadata, and filter methods."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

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

def stub(name):
    return ast.FunctionDef(name=name,
                           args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                              kwonlyargs=[], kw_defaults=[], defaults=[]),
                           body=[ast.Pass()], decorator_list=[])

model_base = ast.ClassDef(name="ModelBase", bases=[], keywords=[],
                          body=[method(BASE_SOURCE, "ModelBase", "filter_tensors")],
                          decorator_list=[])
text_model = ast.ClassDef(
    name="TextModel", bases=[ast.Name(id="ModelBase", ctx=ast.Load())], keywords=[],
    body=[method(BASE_SOURCE, "TextModel", "filter_tensors"),
          stub("set_gguf_parameters"), stub("set_vocab")], decorator_list=[])
euro = ast.ClassDef(
    name="ReferenceEuroBertModel", bases=[ast.Name(id="TextModel", ctx=ast.Load())],
    keywords=[], body=[method(BERT_SOURCE, "EuroBertModel", "set_vocab"),
                       method(BERT_SOURCE, "EuroBertModel", "set_gguf_parameters"),
                       method(BERT_SOURCE, "EuroBertModel", "filter_tensors")], decorator_list=[])
scope = {}
import gguf
scope["gguf"] = gguf
exec(compile(ast.fix_missing_locations(ast.Module(body=[model_base, text_model, euro],
                                                  type_ignores=[])),
              str(BERT_SOURCE), "exec"), scope)

cases = [{"name": "vocab-route", "action": "vocab"}]
pool_values = [[], [["add_pooling_type", "MEAN"]], [["add_pooling_type", "CLS"]],
               [["add_pooling_type", "LAST"], ["add_pooling_type", "MEAN"]]]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(4):
        cases.append({"name": f"metadata-{seed}-{trial}", "action": "metadata",
                      "pooling": rng.choice(pool_values)})
prefixes = ["", "model.", "module.model.", "bert.", "eurobert."]
bodies = ["embeddings.word_embeddings.weight", "embeddings.position_ids",
          "encoder.layer.0.output.dense.weight", "visual.proj.weight", "audio.weight",
          "mlp.experts.weight", "pooler.dense.weight"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"filter-{seed}-{trial}", "action": "filter",
                      "tensor_name": rng.choice(prefixes) + rng.choice(bodies),
                      "generator": f"g{rng.randrange(8)}"})

def norm(value):
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    return value

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *(norm(arg) for arg in args)])
    instance = scope["ReferenceEuroBertModel"]()
    instance.gguf_writer = Writer()
    instance.calls = calls
    instance._set_vocab_gpt2 = lambda: calls.append(["set_vocab_gpt2"])
    instance._try_set_pooling_type = lambda: calls.extend(case.get("pooling", []))
    if case["action"] == "vocab":
        instance.set_vocab()
        case["expected_operations"] = calls
    elif case["action"] == "metadata":
        instance.set_gguf_parameters()
        case["expected_operations"] = [op for op in calls if op != ["parent_set_gguf"]]
    else:
        result = scope["ReferenceEuroBertModel"].filter_tensors(
            (case["tensor_name"], case["generator"]))
        case["expected"] = list(result) if result is not None else None

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} EuroBERT vocabulary, metadata, and filter cases from b13726")
