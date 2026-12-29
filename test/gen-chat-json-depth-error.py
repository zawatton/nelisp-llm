#!/usr/bin/env python3
"""Generate the tojson recursion error from llama.cpp b13726."""

import os
import re
import resource
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = Path(os.environ.get("LLAMA_REF", "../llama-ref")).resolve()
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
result = subprocess.run(
    [str(REF / "build/bin/test-chat-template"), "--no-common",
     "--output", "/dev/null", str(ROOT / "chat-test-tojson-depth-error.jinja")],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
match = re.search(r"(?:Error:|what\(\):) (value is nested more than 128 levels deep)",
                  result.stdout + result.stderr)
if result.returncode == 0 or not match:
    raise SystemExit("reference did not report the expected tojson depth error")
(ROOT / "fixtures/chat-test-tojson-depth-error.expected").write_text(
    match.group(1) + "\n", encoding="utf-8")
print("reference tojson recursion error generated")
