#!/usr/bin/env python3
"""Extract the b13726 built-in chat names into a test input fixture."""

import re
import os
from pathlib import Path

source = (Path(os.environ["LLAMA_REF"]) / "src/src/llama-chat.cpp").read_text(
    encoding="utf-8")
names = re.findall(r'\{\s*"([^"]+)"\s*,\s*LLM_CHAT_TEMPLATE_', source)
quoted = " ".join('"' + name + '"' for name in names)
Path("test/fixtures/chat-builtin-names.el").write_text(
    ";;; Generated from llama.cpp b13726 llama-chat.cpp.\n"
    f"(setq nl-llm-chat-reference-template-names '({quoted}))\n",
    encoding="utf-8")
print(f"reference built-in template names: {len(names)}")
