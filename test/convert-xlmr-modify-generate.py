#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel.modify_tensors on nested fake tensors."""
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
             if isinstance(node, ast.ClassDef) and node.name == "XLMRobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base_method = ast.FunctionDef(
    name="modify_tensors",
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                              ast.arg(arg="name"), ast.arg(arg="bid")],
                       kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
        elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data_torch", ctx=ast.Load())],
        ctx=ast.Load())))], decorator_list=[])
base = ast.ClassDef(name="ReferenceBase", bases=[], keywords=[], body=[base_method],
                    decorator_list=[])
xlmr = ast.ClassDef(name="ReferenceXLMRobertaModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[base, xlmr], type_ignores=[]))
scope = {}
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
scope["gguf"] = gguf
exec(compile(module, str(SOURCE), "exec"), scope)

class Tensor:
    def __init__(self, values):
        self.values = values
    def size(self, dim):
        if dim == 0:
            return len(self.values)
        raise IndexError(dim)
    def __getitem__(self, key):
        if isinstance(key, tuple):
            first = key[0]
            if isinstance(first, slice):
                return Tensor(self.values[first])
            return Tensor(self.values[first])
        return Tensor(self.values[key])
    def float(self):
        return self
    def numpy(self):
        return self.values
    @property
    def T(self):
        return Tensor([list(column) for column in zip(*self.values)])

def plain(value):
    return value.values if isinstance(value, Tensor) else value

def make_values(count, rows, cols):
    return [[[i * 100 + row * 10 + col for col in range(cols)] for row in range(rows)]
            for i in range(count)]

cases = [
    {"name": "token-embedding-lora-a", "tensor_name": "embeddings.word_embeddings.weight.0.lora_A",
     "lora_names": ["query", "passage"], "mapping": {"embeddings.word_embeddings.weight": "token_embd.weight"},
     "values": make_values(2, 2, 3), "offset": None},
    {"name": "token-embedding-lora-b-transpose", "tensor_name": "embeddings.word_embeddings.weight.0.lora_B",
     "lora_names": ["query"], "mapping": {"embeddings.word_embeddings.weight": "token_embd.weight"},
     "values": make_values(1, 2, 3), "offset": None},
    {"name": "token-types-swap", "tensor_name": "embeddings.token_type_embeddings.weight.0.lora_A",
     "lora_names": ["query"], "mapping": {"embeddings.token_type_embeddings.weight": "token_types.weight"},
     "values": make_values(1, 2, 2), "offset": None},
    {"name": "pooler-lora-skipped", "tensor_name": "pooler.dense.weight.0.lora_A",
     "lora_names": ["query"], "mapping": {}, "values": [], "offset": None},
    {"name": "position-offset", "tensor_name": "embeddings.position_embeddings.weight",
     "lora_names": [], "mapping": {}, "values": [[0, 1], [2, 3], [4, 5]], "offset": 1},
    {"name": "lora-count-assert", "tensor_name": "other.weight.0.lora_A",
     "lora_names": ["one", "two"], "mapping": {"other.weight": "other.weight"},
     "values": make_values(1, 2, 2), "offset": None, "expected_error": "AssertionError"},
]
for seed in range(64):
    rng = random.Random(seed)
    shape = rng.choice(["lora", "position", "ordinary"])
    if shape == "lora":
        names = [f"lora-{seed}-{i}" for i in range(rng.randrange(0, 5))]
        source_name = rng.choice(["embeddings.word_embeddings.weight",
                                  "embeddings.token_type_embeddings.weight",
                                  "encoder.layer.0.attention.query.weight", "custom.weight"])
        target_name = rng.choice(["token_embd.weight", "token_types.weight",
                                  "blk.0.attn_q.weight", "custom"])
        suffix = rng.choice([".0.lora_A", ".0.lora_B"])
        rows, cols = rng.randrange(1, 4), rng.randrange(1, 4)
        cases.append({"name": f"seed-{seed}-{shape}", "tensor_name": source_name + suffix,
                      "lora_names": names, "mapping": {source_name: target_name},
                      "values": make_values(len(names), rows, cols), "offset": None})
    elif shape == "position":
        rows, cols = rng.randrange(0, 8), rng.randrange(1, 5)
        offset = rng.choice([None, -rows - 2, -1, 0, 1, rows, rows + 2])
        matrix = [[row * 10 + col for col in range(cols)] for row in range(rows)]
        cases.append({"name": f"seed-{seed}-{shape}",
                      "tensor_name": "embeddings.position_embeddings.weight",
                      "lora_names": [], "mapping": {}, "values": matrix,
                      "offset": offset})
    else:
        rows, cols = rng.randrange(1, 5), rng.randrange(1, 5)
        matrix = [[row * 10 + col for col in range(cols)] for row in range(rows)]
        cases.append({"name": f"seed-{seed}-{shape}",
                      "tensor_name": f"encoder.layer.{seed}.weight", "lora_names": [],
                      "mapping": {}, "values": matrix, "offset": None})

for case in cases:
    model = scope["ReferenceXLMRobertaModel"]()
    model._position_offset = case["offset"]
    model._lora_names = case["lora_names"]
    calls = []
    class Writer:
        def __init__(self, name):
            self.name = name
        def add_tensor(self, name, data, *, raw_dtype):
            calls.append([self.name, name, data, getattr(raw_dtype, "name", raw_dtype)])
    model._lora_files = {name: Writer(name) for name in case["lora_names"]}
    model.map_tensor_name = lambda name, mapping=case["mapping"]: mapping.get(name, name)
    data = Tensor(case["values"])
    try:
        outputs = [[name, plain(value)] for name, value in
                   model.modify_tensors(data, case["tensor_name"], None)]
        case["expected_outputs"] = outputs
        case["expected_writer_calls"] = calls
    except AssertionError:
        case["expected_error"] = "AssertionError"
        case["expected_writer_calls"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa tensor modification cases from b13726")
