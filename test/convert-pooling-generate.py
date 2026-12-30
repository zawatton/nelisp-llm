#!/usr/bin/env python3
"""Execute b13726 ModelBase._try_set_pooling_type using temporary JSON layouts."""
import ast
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "TextModel")
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef)
              and node.name == "_try_set_pooling_type")
scope = {"json": json, "gguf": SimpleNamespace(PoolingType=SimpleNamespace(
    MEAN="MEAN", CLS="CLS", LAST="LAST"))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(SOURCE), "exec"), scope)
reference_method = scope["_try_set_pooling_type"]

cases = [
    {"name": "no-metadata", "hparams": {}},
    {"name": "mean-flag", "modules": [{"type": "sentence_transformers.models.Pooling",
                                          "path": "pool"}],
     "pooling_config": {"pooling_mode_mean_tokens": True}, "hparams": {}},
    {"name": "flag-precedence", "modules": [{"type": "Pooling", "path": "pool"}],
     "pooling_config": {"pooling_mode_mean_tokens": True,
                        "pooling_mode_cls_token": True,
                        "pooling_mode_lasttoken": True, "pooling_mode": "cls"},
     "hparams": {"classifier_pooling": "mean", "classifier_activation": "gelu"}},
    {"name": "mode-last", "modules": [{"type": "Pooling", "path": "pool"}],
     "pooling_config": {"pooling_mode": "lasttoken"}, "hparams": {}},
    {"name": "unsupported-mode", "modules": [{"type": "Pooling", "path": "pool"}],
     "pooling_config": {"pooling_mode": "max"}, "hparams": {}},
    {"name": "embedding-last", "embedding_config": {"pooling": "last_token"},
     "hparams": {}},
    {"name": "embedding-unsupported", "embedding_config": {"pooling": "mean"},
     "hparams": {}},
    {"name": "classifier-invalid", "hparams": {"classifier_pooling": "lasttoken"}},
    {"name": "activation-invalid", "hparams": {"classifier_activation": "relu"}},
    {"name": "classifier-bool", "hparams": {"classifier_pooling": False}},
    {"name": "activation-bool", "hparams": {"classifier_activation": False}},
    {"name": "first-pooling-module", "modules": [
        {"type": "Pooling", "path": "first"}, {"type": "Pooling", "path": "second"}],
     "pooling_config": {"pooling_mode_cls_token": True}, "hparams": {}},
]

for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        shape = rng.randrange(8)
        case = {"name": f"seed-{seed}-{trial}", "hparams": {}}
        if shape in (0, 1, 2, 3):
            case["modules"] = [{"type": "Encoder", "path": "encoder"}]
            if shape != 0:
                case["modules"].append({"type": "PoolingLayer", "path": "pool"})
                field = rng.choice(["pooling_mode_mean_tokens", "pooling_mode_cls_token",
                                    "pooling_mode_lasttoken", "pooling_mode"])
                values = {"pooling_mode_mean_tokens": [True, False, 0, 1],
                          "pooling_mode_cls_token": [True, False, [], [0]],
                          "pooling_mode_lasttoken": [True, False, None],
                          "pooling_mode": ["mean", "cls", "lasttoken", "max", None]}
                case["pooling_config"] = {field: rng.choice(values[field])}
        elif shape == 4:
            case["embedding_config"] = {"pooling": rng.choice(
                ["last_token", "mean", None, "cls", 4, False])}
        if rng.random() < 0.55:
            case["hparams"]["classifier_pooling"] = rng.choice(
                ["mean", "cls", "lasttoken", None, False])
        if rng.random() < 0.55:
            case["hparams"]["classifier_activation"] = rng.choice(
                ["gelu", "silu", "tanh", "relu", None, False])
        cases.append(case)

for case in cases:
    with tempfile.TemporaryDirectory(prefix="convert-pooling-") as temp:
        root = Path(temp)
        if "modules" in case:
            (root / "modules.json").write_text(json.dumps(case["modules"]), encoding="utf-8")
            pooling_path = next((module.get("path") for module in case["modules"]
                                 if module.get("type", "").endswith("Pooling")), None)
            if pooling_path is not None:
                target = root / pooling_path
                target.mkdir(parents=True, exist_ok=True)
                (target / "config.json").write_text(
                    json.dumps(case.get("pooling_config", {})), encoding="utf-8")
        if "embedding_config" in case:
            (root / "embedding_config.json").write_text(
                json.dumps(case["embedding_config"]), encoding="utf-8")
        calls = []
        class Writer:
            def __getattr__(self, name):
                return lambda *args: calls.append([name, *args])
        model = SimpleNamespace(dir_model=root, hparams=case["hparams"],
                                gguf_writer=Writer())
        try:
            reference_method(model)
            case["expected_error"] = None
        except Exception as error:
            case["expected_error"] = str(error)
        case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} pooling cases from b13726 source")
