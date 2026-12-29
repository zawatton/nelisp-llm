#!/usr/bin/env python3
"""Compare simple metadata updates with b13726 gguf_set_metadata.py."""
import os
import shutil
import subprocess

source = "test/fixtures/gguf-metadata.gguf"
reference_script = "/tmp/llama-ref/src/gguf-py/gguf/scripts/gguf_set_metadata.py"
cases = [("test.u8", "17"), ("test.i16", "-17"), ("test.i32", "42"),
         ("test.bool", "false"), ("test.f32", "3.5"), ("test.f64", "-4.25")]
for index, (key, value) in enumerate(cases):
    ref = f"/tmp/setmeta-ref-{index}.gguf"
    out = f"/tmp/setmeta-out-{index}.gguf"
    shutil.copyfile(source, ref)
    shutil.copyfile(source, out)
    subprocess.run(["python3", reference_script, ref, key, value, "--force"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    expression = (f'(progn (load "gguf.el") '
                  f'(nl-llm-gguf-cli-set-metadata "{out}" "{key}" "{value}" nil t) '
                  "(kill-emacs 0))")
    for runtime in ("emacs", "nelisp"):
        command = (["emacs", "-Q", "--batch", "-L", "lisp", "-L", "tools", "--eval", expression]
                   if runtime == "emacs" else
                   [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "-L", "tools", "--eval", expression])
        shutil.copyfile(source, out)
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=os.getcwd())
        if open(ref, "rb").read() != open(out, "rb").read():
            raise SystemExit(f"{runtime} changed bytes differ for {key}={value}")
print("scalar metadata updates match b13726 bytes")
