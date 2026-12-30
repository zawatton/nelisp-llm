#!/usr/bin/env python3
"""Execute b13726 JinaBertV2Model.set_vocab dispatch with tiny tokenizer files."""
import ast
import copy
import json
import random
import sys
import tempfile
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "JinaBertV2Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_vocab"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(
    name="ReferenceBertModel", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="set_vocab",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                                         attr="record_parent", ctx=ast.Load()),
                                      args=[], keywords=[]))], decorator_list=[])],
    decorator_list=[])
jina = ast.ClassDef(name="ReferenceJinaBertV2Model",
                    bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
scope = {"json": json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, jina], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "bert", "config": {"tokenizer_class": "BertTokenizer"}},
    {"name": "roberta-no-json", "config": {"tokenizer_class": "RobertaTokenizer"}},
    {"name": "roberta-whitespace", "config": {"tokenizer_class": "RobertaTokenizer"},
     "tokenizer": {"pre_tokenizer": {"type": "Whitespace"}}},
    {"name": "roberta-other", "config": {"tokenizer_class": "RobertaTokenizer"},
     "tokenizer": {"pre_tokenizer": {"type": "ByteLevel"}}},
    {"name": "unsupported", "config": {"tokenizer_class": "AlbertTokenizer"}},
    {"name": "missing-class", "config": {}},
    {"name": "null-class", "config": {"tokenizer_class": None}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        tokenizer_class = rng.choice(["BertTokenizer", "RobertaTokenizer", "AlbertTokenizer",
                                      "XLMRobertaTokenizer", None])
        config = {} if tokenizer_class == "missing" else {"tokenizer_class": tokenizer_class}
        case = {"name": f"seed-{seed}-{trial}", "config": config}
        if rng.random() < .5:
            case["tokenizer"] = {"pre_tokenizer": {"type": rng.choice(
                ["Whitespace", "ByteLevel", "BertPreTokenizer", None])}}
        cases.append(case)

with tempfile.TemporaryDirectory() as temporary:
    for index, case in enumerate(cases):
        directory = Path(temporary) / str(index)
        directory.mkdir()
        (directory / "tokenizer_config.json").write_text(json.dumps(case["config"]), encoding="utf-8")
        if "tokenizer" in case:
            (directory / "tokenizer.json").write_text(json.dumps(case["tokenizer"]), encoding="utf-8")
        calls = []
        class Writer:
            def add_token_type_count(self, value):
                calls.append(["add_token_type_count", value])
        model = scope["ReferenceJinaBertV2Model"]()
        model.dir_model = directory
        model.gguf_writer = Writer()
        model._set_vocab_whitespace = lambda: calls.append(["set_vocab_whitespace"])
        model._set_vocab_gpt2 = lambda: calls.append(["set_vocab_gpt2"])
        model.record_parent = lambda: calls.append(["parent_set_vocab"])
        try:
            model.set_vocab()
            case["expected_error"] = None
        except Exception as error:
            case["expected_error"] = str(error)
        case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} JinaBERT v2 vocabulary cases from b13726 source")
