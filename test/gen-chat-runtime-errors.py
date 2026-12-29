#!/usr/bin/env python3
"""Generate Jinja recursion error fixtures from llama.cpp b13726."""

import os
import re
import resource
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = Path(os.environ.get("LLAMA_REF", "../llama-ref")).resolve()
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
for name, message in (("tojson-depth", "value is nested more than 128 levels deep"),
                      ("macro-depth", "macro calls are nested more than 128 levels deep"),
                      ("strftime-empty", "strftime_now: failed to format time"),
                      ("strftime-buffer", "strftime_now: failed to format time"),
                      ("int-base-range", "int() base must be 0 or between 2 and 36"),
                      ("int-base-type", "String is not an int value"),
                      ("int-default-type", "String is not an int value"),
                      ("float-default-type", "String is not a float value"),
                      ("float-default-none", "None is not a float value")):
    result = subprocess.run(
        [str(REF / "build/bin/test-chat-template"), "--no-common",
         "--output", "/dev/null", str(ROOT / f"chat-test-{name}-error.jinja")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    match = re.search(r"^Error: (.+)$", result.stdout + result.stderr, re.MULTILINE)
    if result.returncode == 0 or not match or match.group(1) != message:
        raise SystemExit(f"reference did not report the expected {name} error")
    (ROOT / f"fixtures/chat-test-{name}-error.expected").write_text(
        match.group(1) + "\n", encoding="utf-8")
print("reference runtime error fixtures generated")
