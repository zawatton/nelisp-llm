#!/usr/bin/env python3
"""Generate ByteLevel / RobertaProcessing cases through b13726 source."""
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

def run(post, config, added, types, limit):
    obj = Probe()
    obj.special_token_ids = {}
    obj.special_token_types = types
    obj.n_vocab = limit
    obj.load_merges = False
    obj.merges = []
    obj.add_special_token = {}
    obj.chat_template = None
    obj.clean_spaces = None
    tokenizer = {"post_processor": post, "added_tokens": added}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        if config is not None:
            (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        obj._try_load_from_tokenizer_json(path)
    return obj.special_token_ids, obj.add_special_token

def proc(kind, **fields):
    return {"type": kind, **fields}

def spec(token):
    return {"SpecialToken": {"id": token}}

def seq(token):
    return {"Sequence": {"id": token}}

def template(single, pair):
    return proc("TemplateProcessing", single=single, pair=pair)

hand = [
    (proc("ByteLevel"), None, [], ("bos", "eos", "sep"), None),
    (proc("ByteLevel"), {"add_bos_token": True}, [], ("bos", "eos"), None),
    (proc("RobertaProcessing", cls=["<s>", 0], sep=["</s>", 2]), {}, [], ("bos", "eos", "sep"), None),
    (proc("RobertaProcessing", cls=["<s>", 0], sep=["</s>", 2]),
     {"bos_token": "B", "cls_token": "C", "sep_token": "S"}, [], ("bos", "eos", "sep"), None),
    ({"processors": [proc("ByteLevel"), proc("RobertaProcessing", cls=["X", 0], sep=["Y", 1])]},
     {"bos_token": "B", "eos_token": "E"}, [], ("bos", "eos", "sep"), None),
    (proc("mystery"), {"add_bos_token": False}, [], ("bos", "eos"), None),
    ({"processors": []}, {"add_eos_token": True}, [], ("bos", "eos"), None),
    (proc("RobertaProcessing", cls=["token", 0], sep=["token", 1]),
     {"cls_token": "token", "sep_token": "token"}, [{"content": "token", "id": 3}], ("bos", "eos", "sep", "cls"), 8),
    (template([spec("<s>"), seq("A"), spec("</s>")],
              [spec("<s>"), seq("A"), spec("</s>"), seq("B"), spec("</s>")]),
     {"bos_token": "<s>", "eos_token": "</s>", "sep_token": "</s>"},
     [{"content": "<s>", "id": 1}, {"content": "</s>", "id": 2}],
     ("bos", "eos", "sep", "cls"), 8),
    (template([spec("cls"), seq("A"), spec("old-eos")],
              [seq("A"), spec("sep"), spec("old-eos"), seq("B")]),
     {"bos_token": "bos", "cls_token": "cls", "eos_token": "old-eos", "sep_token": "sep"},
     [{"content": "cls", "id": 1}, {"content": "old-eos", "id": 2}, {"content": "sep", "id": 3}],
     ("bos", "eos", "sep", "cls"), 8),
]
cases = [("hand", *x) for x in hand]
types_all = ["bos", "eos", "sep", "cls", "unk", "pad", "mask", "custom"]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        types = tuple(rng.sample(types_all, rng.randrange(1, len(types_all) + 1)))
        proc_types = ["ByteLevel", "RobertaProcessing", "TemplateProcessing", "unknown"]
        processors = []
        for _ in range(rng.randrange(0, 4)):
            kind = rng.choice(proc_types)
            item = proc(kind)
            if kind == "RobertaProcessing":
                item["cls"] = [rng.choice(["<s>", "cls", "same"]), rng.randrange(0, 4)]
                item["sep"] = [rng.choice(["</s>", "sep", "same"]), rng.randrange(0, 4)]
            elif kind == "TemplateProcessing":
                special_ids = ["<s>", "</s>", "sep", "cls", "other"]
                item["single"] = rng.choice([
                    [], [seq("A")], [spec(rng.choice(special_ids)), seq("A")],
                    [spec("<s>"), seq("A"), spec("</s>")],
                    [spec("cls"), seq("A"), spec("sep"), spec("</s>")]])
                item["pair"] = rng.choice([
                    [], [seq("A"), seq("B")],
                    [spec("<s>"), seq("A"), spec("sep"), seq("B"), spec("</s>")],
                    [spec("<s>"), seq("A"), spec("sep"), spec("</s>"), seq("B"), spec("</s>")],
                    [seq("A"), spec("sep"), spec("</s>"), seq("B")]])
            processors.append(item)
        post = rng.choice([None, proc("ByteLevel"), proc("RobertaProcessing", cls=["cls", 0], sep=["sep", 1]),
                           template([spec("<s>"), seq("A"), spec("</s>")],
                                    [spec("<s>"), seq("A"), spec("sep"), spec("</s>"), seq("B")]),
                           {"processors": processors}])
        config = rng.choice([None, {}, {"bos_token": rng.choice([None, "<s>", ""]),
                                      "cls_token": rng.choice([None, "cls", ""]),
                                      "eos_token": rng.choice([None, "</s>", ""]),
                                      "sep_token": rng.choice([None, "sep", ""]),
                                      "add_bos_token": rng.choice([True, False, "x"])}])
        added = [{"content": rng.choice(["<s>", "</s>", "cls", "sep"]), "id": rng.randrange(0, 12)}
                 for _ in range(rng.randrange(0, 5))]
        cases.append((f"seed-{seed}", post, config, added, types, rng.choice([None, 0, 4, 8])))
output = [{"source": source, "post": post, "config": config, "added": added,
           "types": types, "limit": limit,
           "expected": {"ids": (result := run(post, config, added, types, limit))[0], "add": result[1]}}
          for source, post, config, added, types, limit in cases]
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
