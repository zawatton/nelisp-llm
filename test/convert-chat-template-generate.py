#!/usr/bin/env python3
"""Generate chat-template loading cases from b13726 SpecialVocab."""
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

def run(config, main, json_template, extra):
    obj = Probe()
    obj.special_token_ids = {}
    obj.special_token_types = ("bos", "eos")
    obj.n_vocab = None
    obj.load_merges = False
    obj.merges = []
    obj.add_special_token = {}
    obj.chat_template = None
    obj.clean_spaces = None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        if main is not None:
            (path / "chat_template.jinja").write_text(main, encoding="utf-8")
        if json_template is not None:
            (path / "chat_template.json").write_text(json.dumps({"chat_template": json_template}), encoding="utf-8")
        if extra:
            additional = path / "additional_chat_templates"
            additional.mkdir()
            for name, body in extra:
                (additional / f"{name}.jinja").write_text(body, encoding="utf-8")
        obj._try_load_from_tokenizer_json(path)
    return obj.chat_template

hand = [
    ({"chat_template": "config"}, None, None, []),
    ({"chat_template": "config"}, "main", None, []),
    ({"chat_template": "config"}, None, "json", []),
    ({"chat_template": None}, None, None, []),
    ({"dummy": True}, "main\n", "json", []),
    ({"chat_template": [{"name": "x", "template": "c"}]}, "main", "json", []),
    ({"chat_template": 17}, None, "json", []),
    ({"chat_template": "c"}, "main", None, [("first", "A"), ("second", "B\n")]),
    ({}, "unread", "unread-json", []),
]
cases = [("hand", *x) for x in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        config = {"dummy": True}
        if rng.random() < .8:
            config["chat_template"] = rng.choice([None, "cfg", [], [{"name": "n", "template": "t"}], 7])
        main = rng.choice([None, "m", "m\n", "{{x}}"])
        json_template = rng.choice([None, "j", [], ["a", "b"], 4])
        extra = []
        if rng.random() < .4:
            names = rng.sample(["alpha", "beta", "gamma", "delta"], rng.randrange(1, 4))
            extra = [(name, rng.choice([name, name + "\n", "{{ " + name + " }}"])) for name in names]
        cases.append((f"seed-{seed}", config, main, json_template, extra))
output = [{"source": source, "config": config, "main": main,
           "json_template": json_template, "extra": extra,
           "json_file_content": json.dumps({"chat_template": json_template}, ensure_ascii=False),
           "expected": run(config, main, json_template, extra)}
          for source, config, main, json_template, extra in cases]
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
