#!/usr/bin/env python3
"""Execute b13726 BertModel.set_vocab against generated base vocabularies."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_vocab"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(name="ReferenceParent", bases=[], keywords=[], body=[ast.Pass()],
                      decorator_list=[])
reference_class = ast.ClassDef(
    name="ReferenceBertModel", bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())],
    keywords=[], body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, reference_class], type_ignores=[]))

class TokenType:
    CONTROL = 3

class Writer:
    def __init__(self):
        self.operations = []

    def __getattr__(self, name):
        return lambda *args: self.operations.append([name, *args])

class SpecialVocab:
    def __init__(self, directory, n_vocab):
        self.n_vocab = n_vocab

    def add_to_gguf(self, writer):
        writer.operations.append(["add_special_vocab", self.n_vocab])

scope = {"gguf": SimpleNamespace(TokenType=TokenType, SpecialVocab=SpecialVocab)}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_method = scope["ReferenceBertModel"].set_vocab

cases = [
    {"name": "empty", "tokens": [], "token_types": [], "pre_tokenizer": "default"},
    {"name": "normal-prefix-and-continuation", "tokens": ["hello", "##s"],
     "token_types": [1, 1], "pre_tokenizer": "bert"},
    {"name": "control-is-unchanged", "tokens": ["[CLS]", "[SEP]", "##x"],
     "token_types": [3, 3, 1], "pre_tokenizer": "bert"},
    {"name": "user-defined-is-spaced", "tokens": ["[MASK]", "<unused>", " word"],
     "token_types": [4, 0, 2], "pre_tokenizer": "bert"},
    {"name": "length-assertion", "tokens": ["orphan"], "token_types": [],
     "pre_tokenizer": "default"},
    {"name": "explicit-null-count", "tokens": ["x"], "token_types": [1],
     "pre_tokenizer": "bert", "type_vocab_size": None},
    {"name": "zero-count", "tokens": ["x"], "token_types": [1],
     "pre_tokenizer": "bert", "type_vocab_size": 0},
]
token_pool = ["hello", "##ing", "##", "[CLS]", "[SEP]", "[MASK]", "<pad>",
              "a b", "▁already", "", "##word", "[unused1]"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        size = rng.randrange(0, 10)
        tokens = [rng.choice(token_pool) + (str(rng.randrange(4)) if rng.random() < .25 else "")
                  for _ in range(size)]
        token_types = [rng.choice([0, 1, 2, 3, 4, 5]) for _ in range(size)]
        if rng.random() < .08 and token_types:
            token_types.pop()
        case = {"name": f"seed-{seed}-{trial}", "tokens": tokens,
                "token_types": token_types, "pre_tokenizer": rng.choice(["bert", "default", "", "other"])}
        if rng.random() < .5:
            case["type_vocab_size"] = rng.choice([0, 1, 2, 3, None])
        cases.append(case)

for case in cases:
    writer = Writer()
    model = SimpleNamespace(
        get_vocab_base=lambda: (case["tokens"], case["token_types"], case["pre_tokenizer"]),
        hparams=({"type_vocab_size": case["type_vocab_size"]}
                 if "type_vocab_size" in case else {}),
        gguf_writer=writer,
        dir_model="model",
        vocab_size=None)
    try:
        reference_method(model)
        case["expected_error"] = None
    except Exception as error:
        case["expected_error"] = str(error)
    case["expected_vocab_size"] = model.vocab_size
    case["expected_operations"] = writer.operations

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BertModel.set_vocab cases from b13726 source")
