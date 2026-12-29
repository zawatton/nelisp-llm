#!/usr/bin/env python3
"""Compare the layer-bit selector with the exact b13726 C++ lambda."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
source = (llama / "src/src/llama-quant.cpp").read_text()
match = re.search(
    r"auto use_more_bits = \[\]\(const int i_layer, const int n_layers\) -> bool \{(.*?)\n    \};",
    source,
    re.S,
)
if not match:
    raise SystemExit("could not extract b13726 use_more_bits lambda")

with tempfile.TemporaryDirectory(prefix="nl-use-more-bits-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.c"
    exe = temp / "reference"
    expected_path = temp / "expected.el"
    body = match.group(1)
    cpp.write_text(
        "#include <stdio.h>\n"
        "static int use_more_bits(const int i_layer, const int n_layers) {\n"
        + body
        + "\n}\n"
        "int main(void) {\n"
        "  for (int n = 0; n <= 256; ++n)\n"
        "    for (int i = 0; i < n; ++i)\n"
        "      printf(\"(%d %d %d)\\n\", n, i, use_more_bits(i, n));\n"
        "  return 0;\n"
        "}\n"
    )
    subprocess.run(
        [os.environ.get("CC", "cc"), "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    rows = subprocess.run(
        [str(exe)], text=True, capture_output=True, check=True
    ).stdout.splitlines()
    expected_path.write_text("(" + " ".join(rows) + ")\n")

    script = temp / "test.el"
    expected_file = json.dumps(str(expected_path))
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n"
        "(require 'nl-llm-quantize-options)\n"
        f"(let ((cases (with-temp-buffer (insert-file-contents {expected_file}) "
        "(read (current-buffer)))) (n 0))\n"
        "  (dolist (case cases)\n"
        "    (unless (eq (nl-llm-quantize-use-more-bits-p (nth 1 case) (car case)) "
        "                (= (nth 2 case) 1))\n"
        "      (error \"layer selector mismatch: %S\" case))\n"
        "    (setq n (1+ n)))\n"
        "  (princ (format \"use-more-bits PASS cases=%d\\n\" n)))\n"
    )
    runtimes = [
        [
            os.environ.get("EMACS", "emacs"),
            "-Q",
            "--batch",
            "-L",
            str(root / "tools"),
            "-L",
            str(root / "lisp"),
            "-l",
            str(root / "tools/quantize.el"),
        ],
        [
            os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
            "-Q",
            "--batch",
            "-L",
            str(root / "tools"),
            "-L",
            str(root / "lisp"),
            "-l",
            str(root / "tools/quantize.el"),
        ],
    ]
    for runtime in runtimes:
        subprocess.run(runtime + ["-l", str(script)], check=True)
