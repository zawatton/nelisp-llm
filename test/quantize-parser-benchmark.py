#!/usr/bin/env python3
"""Measure quantizer option parser throughput in both supported runtimes."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ITERATIONS = int(os.environ.get("QUANT_PARSER_ITERATIONS", "100000"))
with tempfile.TemporaryDirectory(prefix="nl-quant-parser-bench-") as directory:
    script = Path(directory) / "parser-bench.el"
    script.write_text("\n".join([
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize-options)",
        f"(let ((iterations {ITERATIONS}) (sink nil) (start (float-time)))",
        "  (dotimes (_ iterations)",
        "    (setq sink (nl-llm-quantize-parse-target-type \"q4_k\")))",
        "  (unless (eq sink 'q4_K) (error \"parser benchmark result mismatch\"))",
        "  (princ (format \"parser target-type iterations=%d seconds=%.6f\\n\"",
        "                 iterations (- (float-time) start))))",
    ]) + "\n")
    runtimes = (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    )
    for label, runtime in runtimes:
        print(label, flush=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"),
                                  "-l", str(script)], check=True)
