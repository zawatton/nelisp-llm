#!/usr/bin/env python3
"""Run the pinned b13726 architecture selector and emit test cases."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path


class ModelType:
    TEXT = "text"
    MMPROJ = "mmproj"


def reference_function(source: Path):
    tree = ast.parse((source / "src/conversion/base.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef)
                and n.name == "get_model_architecture")
    module = ast.Module(body=[node], type_ignores=[])
    env = {"ModelType": ModelType, "Any": object}
    exec(compile(ast.fix_missing_locations(module), "base.py", "exec"), env)
    return env[node.name]


def cases():
    return [
        ("top-level-first", {"architectures": ["LlamaForCausalLM", "Unused"]}, "text"),
        ("top-level-empty-model-type", {"architectures": [], "model_type": "llama"}, "text"),
        ("text-config-wins", {"architectures": ["Top"], "text_config": {"architectures": ["Text"]}}, "text"),
        ("vision-config-wins", {"architectures": ["Top"], "vision_config": {"architectures": ["Vision"]}}, "mmproj"),
        ("mmproj-text-fallback", {"text_config": {"architectures": ["Text"]}}, "mmproj"),
        ("ssm-default-layer", {"ssm_cfg": {}}, "text"),
        ("ssm-custom-layer", {"ssm_cfg": {"layer": "Mamba2"}}, "text"),
        ("model-type-fallback", {"model_type": "bert"}, "mmproj"),
        ("missing-architecture", {}, "text"),
        ("null-top-architecture-fallback", {"architectures": None, "model_type": "llama"}, "text"),
        ("null-model-type-error", {"architectures": None, "model_type": None}, "text"),
        ("empty-text-subconfig-error", {"text_config": {"architectures": []}}, "text"),
        ("empty-vision-subconfig-error", {"vision_config": {"architectures": []}}, "mmproj"),
        ("empty-text-fallback-error", {"text_config": {"architectures": []}}, "mmproj"),
        ("null-text-subconfig-fallback", {"text_config": {"architectures": None}, "model_type": "llama"}, "text"),
        ("null-vision-subconfig-fallback", {"vision_config": {"architectures": None}, "model_type": "projector"}, "mmproj"),
        ("null-selected-vision-then-text", {"vision_config": {"architectures": [None]}, "text_config": {"architectures": ["Text"]}}, "mmproj"),
        ("null-selected-text-then-model-type", {"text_config": {"architectures": [None]}, "model_type": "llama"}, "text"),
        ("special-neochat", {"architectures": ["NEOChatModel"], "text_config": {"architectures": ["Wrong"]}}, "text"),
        ("special-stepvl", {"architectures": ["StepVLForConditionalGeneration"], "text_config": {"architectures": ["Wrong"]}}, "text"),
        ("special-sarashina", {"architectures": ["Sarashina2VisionForCausalLM"]}, "text"),
        ("special-exaone", {"architectures": ["Exaone4_5_ForConditionalGeneration"]}, "text"),
        ("special-step37", {"architectures": ["Step3p7ForConditionalGeneration"]}, "text"),
        ("special-kimi3", {"architectures": ["KimiK3ForConditionalGeneration"]}, "text"),
        ("special-kimi31", {"architectures": ["KimiK31ForConditionalGeneration"]}, "text"),
        ("special-nemotron", {"architectures": ["Nemotron3_5TranscribeForConditionalGeneration"]}, "text"),
        ("special-higgs-audio", {"architectures": ["HiggsAudio3Model"]}, "text"),
        ("special-does-not-bypass-mmproj", {"architectures": ["NEOChatModel"], "vision_config": {"architectures": ["Vision"]}}, "mmproj"),
        ("mmproj-text-only-subconfig", {"text_config": {"architectures": ["Text"]}, "model_type": "outer"}, "mmproj"),
        ("text-subconfig-over-empty-top", {"architectures": [], "text_config": {"architectures": ["Text"]}}, "text"),
        ("vision-subconfig-over-empty-top", {"architectures": [], "vision_config": {"architectures": ["Vision"]}}, "mmproj"),
        ("text-model-type-fallback", {"model_type": "qwen2"}, "text"),
        ("mmproj-top-level", {"architectures": ["Projector"]}, "mmproj"),
        ("text-ssm-and-text-subconfig", {"ssm_cfg": {"layer": "Mamba2"}, "text_config": {"architectures": ["Text"]}}, "text"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("/tmp/llama-ref"))
    args = parser.parse_args()
    selector = reference_function(args.source)
    results = []
    for name, config, kind in cases():
        case = {"name": name, "hparams": config, "model_type": kind}
        try:
            case["result"] = selector(config, ModelType.TEXT if kind == "text" else ModelType.MMPROJ)
        except Exception as exc:  # reference exception is itself expected output
            case["error"] = str(exc)
        results.append(case)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"generated {len(results)} cases using b13726 get_model_architecture")


if __name__ == "__main__":
    main()
