#!/usr/bin/env python3
"""Generate b13726 output fixtures for model-template conversation sweeps."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = Path(os.environ.get("LLAMA_REF", "../llama-ref")).resolve()
BIN = REF / "build/bin/test-chat-template"
TEMPLATES = REF / "src/models/templates"
SCENARIOS = {
    "multi-turn": {
        "messages": [
            {"role": "system", "content": "short"},
            {"role": "user", "content": "question 1"},
            {"role": "assistant", "content": "answer 1"},
            {"role": "user", "content": "question 2"},
            {"role": "assistant", "content": "prefill"},
        ],
        "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
    },
    "tool-cycle": {
        "messages": [
            {"role": "user", "content": "look up alpha"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call-1", "type": "function", "function": {
                    "name": "lookup", "arguments": {"query": "alpha"}}}]},
            {"role": "tool", "tool_call_id": "call-1", "name": "lookup",
             "content": "found alpha"},
            {"role": "assistant", "content": "Result: alpha."},
        ],
        "tools": [{"type": "function", "function": {
            "name": "lookup", "description": "Find a value", "parameters": {
                "type": "object", "properties": {"query": {"type": "string"}},
                "required": ["query"]}}}],
        "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
    },
    "multimodal-reasoning-prefill": {
        "messages": [
            {"role": "system", "content": "short"},
            {"role": "user", "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "<image>"}}]},
            {"role": "assistant", "content": "A small red shape.",
             "reasoning_content": "I should inspect the image first."},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Prefill"},
        ],
        "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
    },
    "image-block": {
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "inspect"},
                {"type": "image", "image": "<image>"}]},
            {"role": "assistant", "content": "A small red shape."},
        ],
        "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
    },
    "image-reasoning-variants": {
        "messages": [
            {"role": "system", "content": "Describe the supplied media."},
            {"role": "user", "content": [
                {"type": "text", "text": "Compare these placeholders."},
                {"type": "image_url", "image_url": "<image-url-string>"},
                {"type": "input_image", "image_url": {
                    "url": "<input-image-url>", "detail": "low"}},
                {"type": "image", "image": "<image-payload>"},
                {"type": "video", "video": "<video-payload>"}]},
            {"role": "assistant", "content": "Three image placeholders.",
             "reasoning_content": "I compared the supplied media.",
             "reasoning": "alternate reasoning field"},
            {"role": "assistant", "content": "Prefill"},
        ],
        "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
    },
    "empty-chat-no-prompt": {
        "messages": [], "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": False,
    },
    "empty-chat-with-prompt": {
        "messages": [], "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
    },
    "enable-thinking-on": {
        "messages": [
            {"role": "user", "content": "brief question"},
            {"role": "assistant", "content": "answer",
             "reasoning_content": "private reasoning"},
        ],
        "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
        "enable_thinking": True,
    },
    "enable-thinking-off": {
        "messages": [
            {"role": "user", "content": "brief question"},
            {"role": "assistant", "content": "answer",
             "reasoning_content": "private reasoning"},
        ],
        "tools": [], "bos_token": "<s>", "eos_token": "</s>",
        "add_generation_prompt": True,
        "enable_thinking": False,
    },
}

SCENARIO_TEMPLATE_TOKENS = {
    "image-reasoning-variants": ("image_url", "input_image", "reasoning_content"),
}
SCENARIO_TEMPLATE_NAMES = {
    "empty-chat-no-prompt": (
        "CohereForAI-c4ai-command-r-plus-tool_use.jinja",
        "HuggingFaceTB-SmolLM3-3B.jinja",
        "Kimi-K2-Instruct.jinja",
        "LFM2-8B-A1B.jinja",
        "Qwen-Qwen3-0.6B.jinja",
        "google-gemma-2-2b-it.jinja",
        "ibm-granite-granite-4.1.jinja",
        "llama-cpp-deepseek-r1.jinja",
        "meta-llama-Llama-3.1-8B-Instruct.jinja",
        "mistralai-Mistral-Nemo-Instruct-2407.jinja",
        "muse-glimmer.jinja",
        "openai-gpt-oss-120b.jinja",
    ),
    "empty-chat-with-prompt": (
        "CohereForAI-c4ai-command-r-plus-tool_use.jinja",
        "HuggingFaceTB-SmolLM3-3B.jinja",
        "Kimi-K2-Instruct.jinja",
        "LFM2-8B-A1B.jinja",
        "Qwen-Qwen3-0.6B.jinja",
        "google-gemma-2-2b-it.jinja",
        "ibm-granite-granite-4.1.jinja",
        "llama-cpp-deepseek-r1.jinja",
        "meta-llama-Llama-3.1-8B-Instruct.jinja",
        "mistralai-Mistral-Nemo-Instruct-2407.jinja",
        "muse-glimmer.jinja",
        "openai-gpt-oss-120b.jinja",
    ),
    "enable-thinking-on": (
        "Apertus-8B-Instruct.jinja",
        "CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja",
        "GLM-4.6.jinja", "HuggingFaceTB-SmolLM3-3B.jinja",
        "NVIDIA-Nemotron-Nano-v2.jinja", "Qwen-QwQ-32B.jinja",
        "Qwen-Qwen3-0.6B.jinja", "Qwen3.5-4B.jinja",
        "Reka-Edge.jinja", "deepseek-ai-DeepSeek-V3.2.jinja",
    ),
    "enable-thinking-off": (
        "Apertus-8B-Instruct.jinja",
        "CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja",
        "GLM-4.6.jinja", "HuggingFaceTB-SmolLM3-3B.jinja",
        "NVIDIA-Nemotron-Nano-v2.jinja", "Qwen-QwQ-32B.jinja",
        "Qwen-Qwen3-0.6B.jinja", "Qwen3.5-4B.jinja",
        "Reka-Edge.jinja", "deepseek-ai-DeepSeek-V3.2.jinja",
    ),
}


def elisp(value):
    if value is None:
        return "nil"
    if value is True:
        return "t"
    if value is False:
        return ":false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + " ".join(elisp(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "#s(hash-table test equal)"
        return "(" + " ".join(f"({elisp(key)} . {elisp(item)})"
                              for key, item in value.items()) + ")"
    return repr(value)


results = []
summary = []
errors = []
expected_bytes = bytearray()
with tempfile.TemporaryDirectory(prefix="llm-chat-sweep-") as temporary:
    work = Path(temporary)
    for scenario, data in SCENARIOS.items():
        input_path = work / f"{scenario}.json"
        input_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        good = size = 0
        failed = []
        templates = sorted(TEMPLATES.glob("*.jinja"))
        tokens = SCENARIO_TEMPLATE_TOKENS.get(scenario)
        if tokens:
            templates = [template for template in templates
                         if any(token in template.read_text(encoding="utf-8")
                                for token in tokens)]
        names = SCENARIO_TEMPLATE_NAMES.get(scenario)
        if names:
            templates = [template for template in templates if template.name in names]
        for template in templates:
            output = work / "output"
            try:
                proc = subprocess.run(
                    [str(BIN), "--no-common", "--json", str(input_path),
                     "--output", str(output), str(template)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
            except OSError as error:
                raise SystemExit(f"cannot run b13726 chat reference: {error}")
            if proc.returncode == 0 and output.exists():
                raw = output.read_bytes()
                offset = len(expected_bytes)
                expected_bytes.extend(raw)
                results.append((scenario, template.name, offset, len(raw)))
                good += 1
                size += len(raw)
            else:
                failed.append(template.name)
                log = proc.stdout.decode("utf-8", errors="replace").splitlines()
                diagnostic = next((line.removeprefix("Error: ").strip()
                                   for line in log if line.startswith("Error: ")),
                                  f"reference exited {proc.returncode} without an Error line")
                errors.append((scenario, template.name, diagnostic))
            output.unlink(missing_ok=True)
        summary.append((scenario, good, len(failed), size, failed))

manifest = ";;; Generated by gen-chat-model-sweep.py.\n"
manifest += "(setq nl-llm-chat-model-sweep-inputs\n      '(" + "\n        ".join(
    f"({json.dumps(scenario)} . {elisp(data)})"
    for scenario, data in SCENARIOS.items()) + "))\n"
manifest += "(setq nl-llm-chat-model-sweep-results\n      '(" + "\n        ".join(
    f"({json.dumps(scenario)} {json.dumps(name)} {offset} {length})"
    for scenario, name, offset, length in results) + "))\n"
manifest += "(setq nl-llm-chat-model-sweep-errors\n      '(" + " ".join(
    f"({json.dumps(scenario)} {json.dumps(name)} {json.dumps(message)})"
    for scenario, name, message in errors) + "))\n"
(ROOT / "fixtures/chat-model-sweep-data.el").write_text(manifest, encoding="utf-8")
(ROOT / "fixtures/chat-model-sweep-outputs.bin").write_bytes(expected_bytes)
for scenario, good, bad, size, failed in summary:
    print(f"model sweep {scenario}: {good} outputs, {bad} reference errors, {size} bytes")
    if failed:
        print(f"model sweep {scenario} reference errors: {', '.join(failed)}")
print(f"model sweep total expected bytes: {len(expected_bytes)}")
