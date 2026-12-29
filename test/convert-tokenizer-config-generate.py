#!/usr/bin/env python3
"""Generate SpecialVocab tokenizer_config tests through b13726 source."""
import ast
import json
import random
import sys
import tempfile
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/gguf-py/gguf/vocab.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpecialVocab")
methods = [next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
           for name in ("_set_special_token", "_try_load_from_tokenizer_json")]
for method in methods:
    method.decorator_list = []
    method.returns = None
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
class Logger:
    def warning(self, *_args, **_kwargs):
        pass
namespace = {"json": json, "logger": Logger()}
probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=methods, decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def run(config, added, tokenizer_present, limit, types):
    obj = Probe()
    obj.special_token_ids = {}
    obj.special_token_types = types
    obj.n_vocab = limit
    obj.load_merges = False
    obj.merges = []
    obj.add_special_token = {}
    obj.chat_template = None
    obj.clean_spaces = None
    obj.normalizer_nfc = obj.normalizer_lowercase = obj.normalizer_strip_accents = None
    obj.metaspace_prepend_scheme = None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        if tokenizer_present:
            (path / "tokenizer.json").write_text(json.dumps({"added_tokens": added}), encoding="utf-8")
        (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        try:
            result = obj._try_load_from_tokenizer_json(path)
            return {"ok": True, "result": result, "ids": obj.special_token_ids,
                    "add": obj.add_special_token, "clean": obj.clean_spaces,
                    "chat": obj.chat_template}
        except Exception as error:
            return {"ok": False, "error": str(error), "ids": obj.special_token_ids,
                    "add": obj.add_special_token, "clean": obj.clean_spaces,
                    "chat": obj.chat_template}

hand = [
    ({}, [], False),
    ({"bos_token": "<s>"}, [{"content": "<s>", "id": 1}], True),
    ({"bos_token": {"content": "<s>"}, "eos_token": "</s>"},
     [{"content": "<s>", "id": 2}, {"content": "</s>", "id": 3}], True),
    ({"add_bos_token": True, "add_eos_token": False, "clean_up_tokenization_spaces": False}, [], False),
    ({"chat_template": "{{ messages }}", "clean_up_tokenization_spaces": True}, [], False),
    ({"chat_template": [{"name": "default", "template": "x"}]}, [], False),
    ({"chat_template": 7}, [], False),
    ({"bos_token": "same", "eos_token": "same"},
     [{"content": "same", "id": 4}, {"content": "same", "id": 5}], True),
    ({"pad_token": {"content": 12}, "cls_token": "x"}, [{"content": "x", "id": 6}], True),
]
cases = [("hand", config, added, present, 10, ("bos", "eos", "pad", "cls"))
         for config, added, present in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        types = tuple(rng.sample(["bos", "eos", "unk", "sep", "pad", "cls", "mask", "custom"],
                                 rng.randrange(1, 9)))
        added = [{"content": rng.choice(["<s>", "</s>", "x", "space token"]),
                  "id": rng.choice([0, 1, 5, 12, False, "3"])}
                 for _ in range(rng.randrange(0, 6))]
        config = {}
        for typ in types:
            if rng.random() < .6:
                config[f"{typ}_token"] = rng.choice(["<s>", "</s>", "x", {"content": "x"}, None, 7])
            if rng.random() < .5:
                config[f"add_{typ}_token"] = rng.choice([True, False, "yes", None])
        if rng.random() < .4:
            config["clean_up_tokenization_spaces"] = rng.choice([True, False, None, 0])
        if rng.random() < .5:
            config["chat_template"] = rng.choice([None, "t", [], [{"name": "n", "template": "t"}], 1])
        cases.append((f"seed-{seed}", config, added, rng.choice([True, False]),
                      rng.choice([None, 0, 2, 8]), types))
output = []
for source, config, added, present, limit, types in cases:
    output.append({"source": source, "config": config, "added": added,
                   "tokenizer_present": present, "limit": limit, "types": types,
                   "expected": run(config, added, present, limit, types)})
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
