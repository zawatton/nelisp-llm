#!/usr/bin/env python3
"""Generate Anthropic conversion cases by calling the b13726 server library."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=Path, default=Path("/tmp/llama-ref"))
parser.add_argument("--output", type=Path,
                    default=Path("test/fixtures/server-anthropic-conversion.json"))
args = parser.parse_args()
source = args.reference / "src"
library = args.reference / "build/bin"
cases = [
    ("plain-text", {"messages": [{"role": "user", "content": "Hello"}]}),
    ("system-blocks", {
        "system": [{"type": "text", "text": "Be concise."},
                   {"type": "image", "source": {"type": "url", "url": "ignored"}},
                   {"type": "text", "text": " Use plain words."}],
        "messages": [{"role": "user", "content": "Explain."}],
    }),
    ("assistant-tool-and-images", {
        "messages": [
            {"role": "assistant", "content": [
                {"type": "text", "text": "Before"},
                {"type": "thinking", "thinking": "Plan"},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup",
                 "input": {"z": 1, "a": "x"}},
            ]},
            {"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                "data": "YWJj"}},
                {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}},
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                             "content": [{"type": "text", "text": "found"},
                                                         {"type": "tool_reference",
                                                          "tool_name": "lookup"}]}]},
        ],
    }),
    ("tool-result-text", {"messages": [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                         "content": [{"type": "text", "text": "a"},
                                                     {"type": "text", "text": "b"}]}]},
    ]}),
    ("empty-tool-input", {"messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "empty",
                                              "name": "ping"}]},
    ], "tool_choice": {"type": "auto"}}),
    ("all-generation-options", {
        "system": "x-anthropic-billing-header: cc_version=2; cch=abcde;Prompt.",
        "messages": [{"role": "user", "content": "Go"}],
        "max_tokens": 12, "temperature": 0.2, "top_p": 0.8, "top_k": 7,
        "stop_sequences": ["STOP"], "stream": True,
        "chat_template_kwargs": {"reasoning_effort": "low"}, "id_slot": 2,
        "tools": [{"name": "lookup", "description": "Find a record",
                   "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
                   "defer_loading": True}],
        "tool_choice": {"type": "tool", "name": "lookup"},
        "thinking": {"type": "enabled", "budget_tokens": 320},
        "output_config": {"effort": "high"}, "metadata": {"user_id": "caller-1"},
        "extra_params": {"top_p": 0.6, "seed": 42},
    }),
    ("empty-array-and-any-tool", {"messages": [], "tools": [],
                                   "tool_choice": {"type": "any"}}),
]

with tempfile.TemporaryDirectory(prefix="llm-anthropic-fixture-") as directory:
    executable = Path(directory) / "reference-convert"
    include = [source / "include", source / "ggml/include", source / "tools/mtmd",
               source, source / "tools/server", source / "common"]
    command = ["g++", "-std=c++17", *[f"-I{path}" for path in include],
               str(Path(__file__).with_name("server-anthropic-conversion-reference.cpp")),
               f"-L{library}", f"-Wl,-rpath,{library}", "-lllama-server-impl",
               "-lllama-common", "-o", str(executable)]
    subprocess.run(command, check=True)
    wire = "".join(json.dumps(request, separators=(",", ":")) + "\n"
                   for _, request in cases)
    result = subprocess.run([str(executable)], input=wire, text=True, capture_output=True,
                            check=True, env={"LD_LIBRARY_PATH": str(library)})
converted = [json.loads(line) for line in result.stdout.splitlines()]
records = [{"case": name, "request": request, "converted": expected}
           for (name, request), expected in zip(cases, converted, strict=True)]
args.output.write_text(json.dumps({"cases": records}, indent=2) + "\n")
print(f"reference Anthropic conversion fixture captured: {args.output}")
