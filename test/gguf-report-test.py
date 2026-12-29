#!/usr/bin/env python3
"""Compare the GGUF dump scalar reports with b13726."""
import os
import subprocess

fixture = "test/fixtures/gguf-tensors.gguf"
root = os.getcwd()
for flag in ("--data-offset", "--data-alignment"):
    reference = subprocess.check_output([
        "python3", "/tmp/llama-ref/src/gguf-py/gguf/scripts/gguf_dump.py",
        fixture, flag
    ], text=True)
    for runtime in ("emacs", "nelisp"):
        expression = (f'(progn (load "gguf.el") '
                      f'(nl-llm-gguf-cli-main \'("{flag}" "{fixture}")) '
                      "(kill-emacs 0))")
        command = (["emacs", "-Q", "--batch", "-L", "lisp", "-L", "tools", "--eval", expression]
                   if runtime == "emacs" else
                   [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "-L", "tools", "--eval", expression])
        actual = subprocess.check_output(command, text=True, cwd=root)
        if actual != reference:
            raise SystemExit(f"{runtime} {flag}: reference={reference!r} actual={actual!r}")
print("GGUF data offset and alignment reports match b13726")
