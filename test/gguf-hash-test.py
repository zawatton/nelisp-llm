#!/usr/bin/env python3
"""Compare gguf-hash reports with b13726 (with a no-op tqdm shim)."""
import os
import subprocess
import sys

fixture = "test/fixtures/gguf-tensors.gguf"
shim = '''import runpy,sys,types\nclass Bar:\n def __init__(self,*a,**k): pass\n def update(self,*a): pass\n def close(self): pass\nm=types.ModuleType("tqdm"); m.tqdm=Bar; sys.modules["tqdm"]=m\nsys.argv=["gguf_hash.py",sys.argv[1],*sys.argv[2:]]\nrunpy.run_path("/tmp/llama-ref/src/gguf-py/gguf/scripts/gguf_hash.py",run_name="__main__")'''
for flags in ([], ["--no-layer"]):
    expected = subprocess.check_output([sys.executable, "-c", shim, fixture, *flags], text=True)
    for runtime in ("emacs", "nelisp"):
        arguments = " ".join([f'"{flag}"' for flag in ["--hash", *flags, fixture]])
        expression = (f'(progn (load "gguf.el") '
                      f'(nl-llm-gguf-cli-main \'({arguments})) (kill-emacs 0))')
        command = (["emacs", "-Q", "--batch", "-L", "lisp", "-L", "tools", "--eval", expression]
                   if runtime == "emacs" else
                   [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "-L", "tools", "--eval", expression])
        actual = subprocess.check_output(command, text=True)
        if actual != expected:
            raise SystemExit(f"{runtime} {flags}: reference={expected!r} actual={actual!r}")
print("GGUF per-tensor and combined hashes match b13726")
