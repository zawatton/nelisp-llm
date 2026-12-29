#!/usr/bin/env python3
"""Execute b13726 TextModel.__init__ on generated hparam dictionaries."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
text = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
find_hparam = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == "find_hparam")
initialize = next(n for n in text.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
for node in (find_hparam, initialize):
    node.returns = None
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    if node.args.vararg:
        node.args.vararg.annotation = None
    if node.args.kwarg:
        node.args.kwarg.annotation = None

class ProbeBase:
    def __init__(self, *args, **kwargs):
        del args
        self.hparams = kwargs["hparams"]
        self.is_mistral_format = False

namespace = {
    "ProbeBase": ProbeBase,
    "get_model_architecture": lambda hparams, model_type: "DummyForCausalLM",
    "gguf": type("GGUF", (), {"get_tensor_name_map": staticmethod(lambda arch, count: None)}),
}
class_node = ast.ClassDef(name="Probe", bases=[ast.Name(id="ProbeBase", ctx=ast.Load())],
                          keywords=[], body=[initialize], decorator_list=[])
module = ast.Module(body=[find_hparam, class_node], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
namespace["ProbeBase"].find_hparam = namespace["find_hparam"]
Probe = namespace["Probe"]
Probe.model_type = "text"
Probe.model_arch = "dummy"

def run(config):
    probe = Probe(hparams=config)
    return {"hparams": probe.hparams, "block_count": probe.block_count,
            "rope_parameters": probe.rope_parameters}

hand = [
    {"num_hidden_layers": i, "hidden_size": i * 7} for i in range(1, 8)
]
hand += [
    {"n_layers": 2, "text_config": {"num_hidden_layers": 9, "rope_theta": 10000}},
    {"num_hidden_layers": 4, "text_config": {"num_hidden_layers": 8}},
    {"n_layer": 3, "rope_theta": 10000},
    {"num_layers": 5, "rope_scaling": {"type": "linear", "factor": 2}},
    {"num_hidden_layers": 6, "rope_parameters": {"type": "yarn", "factor": 4}},
    {"num_hidden_layers": 7, "local_rope_theta": 5000},
    {"num_hidden_layers": 8, "global_rope_theta": 8000, "local_rope_theta": 4000},
    {"num_hidden_layers": 9, "rope_theta": 10000, "rope_pct": 0.5,
     "original_max_position_embeddings": 2048},
    {"num_hidden_layers": 10, "rope_parameters": {"full_attention": {}}},
    {"num_hidden_layers": 11, "rope_parameters": {"sliding_attention": {}}},
    {"num_hidden_layers": 12, "rope_parameters": {"rope_theta": 12, "rope_type": "custom"},
     "rope_theta": 99},
    {"num_hidden_layers": 13, "rope_parameters": None, "rope_scaling": {"type": "linear"}},
    {"num_hidden_layers": 14, "rope_parameters": {}, "rope_scaling": {"type": "linear"}},
    {"num_hidden_layers": 15, "rope_parameters": {"type": None}, "rope_theta": 77},
    {"num_hidden_layers": 16, "text_config": {"num_layers": 17, "extra": True},
     "rope_percent": 0.75},
    {"num_hidden_layers": 18, "rope_parameters": {"full_attention": None},
     "rope_theta": 55, "local_rope_theta": 44},
    {}, {"hidden_size": 32}, {"text_config": {"num_hidden_layers": 2}},
    {"layers": 3}, {"n_layer": None},
]
cases = [("hand", c) for c in hand]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        aliases = ["n_layers", "num_hidden_layers", "n_layer", "num_layers"]
        cfg = {rng.choice(aliases): rng.randrange(0, 512)}
        if rng.random() < .45:
            cfg["text_config"] = {rng.choice(aliases): rng.randrange(1, 128),
                                  "text_marker": seed}
        if rng.random() < .7:
            rope = {}
            if rng.random() < .55:
                rope[rng.choice(["type", "rope_type"])] = rng.choice(["linear", "yarn", "dynamic"])
            if rng.random() < .4:
                rope["rope_theta"] = rng.choice([10000, 500000, None])
            if rng.random() < .2:
                rope[rng.choice(["full_attention", "sliding_attention"])] = {}
            cfg[rng.choice(["rope_parameters", "rope_scaling"])] = rope
        for key in ("global_rope_theta", "local_rope_theta", "partial_rotary_factor",
                    "original_max_position_embeddings"):
            if rng.random() < .2:
                cfg[key] = rng.choice([None, 0.5, 10000, 2048])
        cases.append((f"seed-{seed}", cfg))

out = []
for source, config in cases:
    try:
        expected = {"ok": True, "value": run(config)}
    except Exception as error:
        expected = {"ok": False, "error": str(error)}
    out.append({"source": source, "input": config, "expected": expected})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
print(f"generated {len(out)} TextModel hparam cases from b13726")
