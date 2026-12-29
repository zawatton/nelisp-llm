#!/usr/bin/env python3
"""Run b13726 TextModel.get_vocab_base's token assembly loop on varied data."""
import ast
import json
import random
import sys
from pathlib import Path

import gguf

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
model_base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
text_model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
method = next(n for n in text_model.body if isinstance(n, ast.FunctionDef) and n.name == "get_vocab_base")
loop = next(n for n in method.body if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
            and isinstance(n.iter.func, ast.Name) and n.iter.func.id == "range")
look = next(n for n in text_model.body if isinstance(n, ast.FunctionDef)
            and n.name == "does_token_look_special")

def run_reference(case):
    class FakeTokenizer:
        def encode(self, token, add_special_tokens=False):
            return token
        def decode(self, token):
            return case["decode"].get(token, token)

    class FakeModel:
        tokenizer = FakeTokenizer()
    ns = {"gguf": gguf, "self": FakeModel(), "tokenizer": FakeModel.tokenizer,
          "logger": type("Log", (), {"info": staticmethod(lambda *a: None)})(),
          "vocab_size": case["size"],
          "reverse_vocab": {int(i): t for t, i in case["vocab"]},
          "added_vocab": {t: i for t, i in case["added"]},
          "added_tokens_decoder": {int(i): type("Added", (), meta)()
                                    for i, meta in case["decoder"]},
          "tokens": [], "toktypes": []}
    fn = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                         kw_defaults=[], defaults=[]), body=[loop, ast.Return(ast.Tuple(
                         elts=[ast.Name("tokens", ast.Load()), ast.Name("toktypes", ast.Load())],
                         ctx=ast.Load()))], decorator_list=[])
    klass = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[look], decorator_list=[])
    ns["self"] = None
    module = ast.fix_missing_locations(ast.Module(body=[klass, fn], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), ns)
    ns["self"] = ns["Probe"]()
    tokens, types = ns["run"]()
    return tokens, [int(x) for x in types]

specials = ["<|start|>", "<pad>", "ordinary", "<unused7>", "<|x|>", "▁space"]
cases = []
for i, token in enumerate(specials):
    cases.append({"vocab": [[token, i]], "size": i + 2, "added": [], "decoder": [],
                  "decode": {}, "pre": f"case-{i}"})
for seed in range(64):
    rng = random.Random(seed)
    shape = seed % 8
    count = rng.randrange(2, 14)
    vocab = []
    for i in range(count):
        token = (f"token{i}" if shape == 0 else rng.choice(specials) + str(i) if shape == 1
                 else "▁" + rng.choice(["word", "name", "x"]) + str(i) if shape == 2
                 else rng.choice(["alpha", "<|role|>", "<unused3>", "<pad>", "🌧️", "é"]) + str(i))
        vocab.append([token, i + (1 if shape in (3, 7) and i > 1 else 0)])
    size = max(i for _, i in vocab) + rng.randrange(1, 4)
    added = []
    decoder = []
    decode = {}
    for token, ident in vocab:
        if rng.randrange(3) == 0:
            added.append([token, ident])
            normalized = bool(rng.randrange(2))
            special = bool(rng.randrange(2))
            decoder.append([ident, {"normalized": normalized, "special": special}])
            if not normalized:
                decode[token] = rng.choice([token, token.replace("▁", " "), "decoded-" + token])
    cases.append({"vocab": vocab, "size": size, "added": added, "decoder": decoder,
                  "decode": decode, "pre": f"seed-{seed}-pre"})

for case in cases:
    case["tokens"], case["types"] = run_reference(case)
Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
print(f"generated {len(cases)} token assembly cases from b13726 source loop")
