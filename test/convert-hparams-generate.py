#!/usr/bin/env python3
"""Generate hparams fallback cases from b13726 ModelBase.load_hparams."""

from __future__ import annotations

import argparse
import ast
import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class AutoConfig:
    @staticmethod
    def from_pretrained(*_args, **_kwargs):
        raise RuntimeError("transformers intentionally absent in this test")


class Logger:
    def warning(self, *_args, **_kwargs):
        pass


def reference_method(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    model_base = next(n for n in tree.body
                      if isinstance(n, ast.ClassDef) and n.name == "ModelBase")
    method = next(n for n in model_base.body
                  if isinstance(n, ast.FunctionDef) and n.name == "load_hparams")
    method.decorator_list = []
    env = {"Any": Any, "Path": Path, "ModelBase": SimpleNamespace(
        load_hparams_guess=lambda _directory: None), "AutoConfig": AutoConfig,
        "logger": Logger(), "json": json}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 "base.py", "exec"), env)
    return env[method.name]


def hand_configs():
    return [
        ("ordinary", {"model_type": "llama", "hidden_size": 32}, False, True),
        ("empty-object", {}, False, True),
        ("llm-config", {"llm_config": {"hidden_size": 16}}, False, True),
        ("lm-config", {"lm_config": {"hidden_size": 17}}, False, True),
        ("thinker-config", {"thinker_config": {"text_config": {"hidden_size": 18}}}, False, True),
        ("language-config", {"language_config": {"hidden_size": 19}}, False, True),
        ("lfm-config", {"lfm": {"hidden_size": 20}}, False, True),
        ("multiple-wrapper-priority", {"llm_config": {"id": 1}, "lm_config": {"id": 2}, "lfm": {"id": 3}}, False, True),
        ("wrapper-non-dict-values", {"llm_config": False, "lm_config": 0}, False, True),
        ("wrapper-null-values", {"llm_config": None, "lfm": None, "model_type": "llama"}, False, True),
        ("mistral-params", {"dim": 32, "n_layers": 2}, True, False),
        ("guess-disabled", {"architectures": ["LlamaForCausalLM"]}, False, False),
        ("nested-array", {"vision_config": {"shape": [1, 2, 3]}}, False, True),
        ("boolean-and-null", {"enabled": True, "disabled": False, "none": None}, False, True),
        ("nested-wrapper-overwrites-existing", {"text_config": {"old": 1}, "lfm": {"new": 2}}, False, True),
        ("lfm-last-wrapper-wins", {"llm_config": {"id": 1}, "lfm": {"id": 2}}, False, True),
    ]


def random_configs():
    cases = []
    wrappers = ["llm_config", "lm_config", "thinker_config", "language_config", "lfm"]
    for seed in range(32):
        rng = random.Random(seed)
        for index in range(12):
            config = {"model_type": rng.choice(["llama", "qwen2", "gemma", "custom"]),
                      "depth": rng.randrange(0, 100),
                      "flag": rng.choice([True, False, None])}
            for wrapper in rng.sample(wrappers, rng.randrange(0, 4)):
                if wrapper == "thinker_config":
                    config[wrapper] = {"text_config": {"hidden_size": rng.randrange(1, 5000),
                                                        "seed": seed}}
                else:
                    config[wrapper] = {"hidden_size": rng.randrange(1, 5000),
                                       "tag": f"{seed}-{index}"}
            cases.append((f"seed-{seed}-case-{index}", config,
                          bool(rng.random() < 0.1), bool(rng.random() < 0.5)))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    load_hparams = reference_method(args.source)
    cases = [(name, config, mistral, guess)
             for name, config, mistral, guess in hand_configs()]
    cases.extend(random_configs())
    results = []
    for index, (name, config, mistral, guess) in enumerate(cases):
        directory = args.output / f"case-{index:04d}"
        directory.mkdir()
        config_name = "params.json" if mistral else "config.json"
        (directory / config_name).write_text(json.dumps(config), encoding="utf-8")
        try:
            result = load_hparams(directory, mistral, guess)
            results.append({"name": name, "directory": directory.name,
                            "mistral": mistral, "guess": guess, "result": result})
        except Exception as exc:
            results.append({"name": name, "directory": directory.name,
                            "mistral": mistral, "guess": guess, "error": str(exc)})
    (args.output / "hparams-cases.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"generated {len(results)} load_hparams cases from b13726 AST")


if __name__ == "__main__":
    main()
