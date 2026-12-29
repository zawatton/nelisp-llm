#!/usr/bin/env python3
"""Compare JSON dump metadata with b13726 gguf_dump.py."""
import json
import os
import subprocess

reference = "/tmp/llama-ref/src/gguf-py/gguf/scripts/gguf_dump.py"
fixtures = ["test/fixtures/gguf-metadata.gguf", "test/fixtures/gguf-tensors.gguf"]
options = [(), ("--no-tensors",), ("--json",), ("--json", "--json-array"),
           ("--json", "--json-array", "--no-tensors"), ("--markdown",),
           ("--markdown", "--no-tensors")]
for fixture in fixtures:
    for flags in options:
        ref = subprocess.check_output(["python3", reference, fixture, *flags], text=True)
        expected = json.loads(ref) if "--json" in flags else ref
        for runtime in ("emacs", "nelisp"):
            args = [*flags, fixture]
            if "--markdown" not in flags:
                args.insert(0, "--dump")
            quoted = " ".join(json.dumps(arg) for arg in args)
            expression = (f'(progn (load "gguf.el") '
                          f'(nl-llm-gguf-cli-main \'({quoted})) (kill-emacs 0))')
            command = (["emacs", "-Q", "--batch", "-L", "lisp", "-L", "tools", "--eval", expression]
                       if runtime == "emacs" else
                       [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                        "-L", "lisp", "-L", "tools", "--eval", expression])
            output = subprocess.check_output(command, text=True)
            actual = json.loads(output) if "--json" in flags else output
            if actual != expected:
                raise SystemExit(f"{runtime} dump mismatch for {fixture} {flags}")
print("GGUF text and JSON dump modes match b13726 for metadata and tensor fixtures")
