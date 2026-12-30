#!/usr/bin/env python3
"""Check the chat slash-command dispatch against the pinned CLI source."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "test/generate-cli-options.py"
spec = importlib.util.spec_from_file_location("cli_option_generator", GENERATOR)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)

reference = (generator.DEFAULT_REF.parents[2] / "tools/cli/cli-context.cpp").read_text(
    encoding="utf-8")
implementation = (ROOT / "lisp/nl-llm-cli.el").read_text(encoding="utf-8")
command_start = implementation.index("(defun nl-llm-cli--command ")
command_end = implementation.index("(defun nl-llm-cli-run ", command_start)
implementation = implementation[command_start:command_end]
source_commands = set(re.findall(
    r'string_starts_with\(buffer,\s*"(/[^" ]+(?: )?)"\)', reference))
lisp_commands = set(re.findall(r'string-prefix-p\s+"(/[^" ]+(?: )?)"\s+input',
                               implementation))
if source_commands != lisp_commands:
    raise SystemExit("chat command dispatch differs from cli-context.cpp: "
                     f"missing={sorted(source_commands - lisp_commands)!r} "
                     f"extra={sorted(lisp_commands - source_commands)!r}")
print(f"source-session-commands={len(source_commands)} exact prefix matches")
