#!/usr/bin/env python3
"""Run b13726 config-token loading against generated config.json inputs."""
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
           for name in ("_set_special_token", "_try_load_from_config_json")]
for method in methods:
    method.decorator_list = []
    method.returns = None
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
class Logger:
    def warning(self, *_args, **_kwargs):
        pass
namespace = {"logger": Logger(), "json": json}
probe_class = ast.ClassDef(name="Probe", bases=[], keywords=[], body=methods, decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[probe_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Probe = namespace["Probe"]

def run(config, n_vocab, token_types):
    probe = Probe()
    probe.special_token_ids = {}
    probe.n_vocab = n_vocab
    probe.special_token_types = token_types
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        if config is not None:
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        result = probe._try_load_from_config_json(path)
    return result, probe.special_token_ids

hand = [
    None, {}, {"bos_token_id": 1}, {"bos_token_id": 1, "eos_token_id": 2},
    {"text_config": {"bos_token_id": 3}},
    {"bos_token_id": None, "text_config": {"bos_token_id": 4}},
    {"bos_token_id": 0, "text_config": {"bos_token_id": 4}},
    {"bos_token_id": 9, "text_config": {"bos_token_id": 1}},
    {"pad_token_id": True},
    {"text_config": {"unk_token_id": 2, "sep_token_id": 3}},
    {"cls_token_id": 100}, {"mask_token_id": "7"},
]
cases = [("hand", config, n, types) for config, n, types in
         [(x, 8, ("bos", "eos", "unk", "sep", "pad", "cls", "mask")) for x in hand]
         + [({}, None, ("custom",)), ({"custom_token_id": 5}, 5, ("custom",))]]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        types = tuple(rng.sample(["bos", "eos", "unk", "sep", "pad", "cls", "mask", "custom"],
                                 rng.randrange(1, 9)))
        values = [None, False, True, rng.randrange(0, 12), rng.random(), "3"]
        config = {f"{typ}_token_id": rng.choice(values) for typ in types if rng.random() < .7}
        if rng.random() < .6:
            config["text_config"] = {f"{typ}_token_id": rng.choice(values) for typ in types if rng.random() < .7}
        cases.append((f"seed-{seed}", config, rng.choice([None, 0, 1, 4, 8]), types))

output = []
for source, config, limit, types in cases:
    try:
        result, ids = run(config, limit, types)
        expected = {"ok": True, "result": result, "ids": ids}
    except Exception as error:
        expected = {"ok": False, "error": str(error), "ids": {}}
    output.append({"source": source, "config": config, "limit": limit,
                   "types": types, "expected": expected})
Path(sys.argv[1]).write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
