#!/usr/bin/env python3
"""Compare the copy/new metadata path with b13726."""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFWriter  # noqa: E402

source = "/tmp/gguf-new-meta-source.gguf"
expected = "/tmp/gguf-new-meta-reference.gguf"
writer = GGUFWriter(source, "test")
writer.add_string("general.name", "before")
writer.add_string("general.description", "keep")
writer.add_uint16("sample.u16", 513)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()

shim = '''import runpy,sys,types\nclass Bar:\n def __init__(self,*a,**k): pass\n def update(self,*a): pass\n def close(self): pass\nm=types.ModuleType("tqdm"); m.tqdm=Bar; sys.modules["tqdm"]=m\nsys.argv=["gguf_new_metadata.py",sys.argv[1],sys.argv[2],"--general-name","after","--remove-metadata","sample.u16","--force"]\nrunpy.run_path("/tmp/llama-ref/src/gguf-py/gguf/scripts/gguf_new_metadata.py",run_name="__main__")'''
subprocess.run([sys.executable, "-c", shim, source, expected], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for runtime in ("emacs", "nelisp"):
    output = f"/tmp/gguf-new-meta-{runtime}.gguf"
    Path(output).unlink(missing_ok=True)
    expression = (f'(progn (load "gguf.el") '
                  f'(nl-llm-gguf-cli-new-metadata "{source}" "{output}" '
                  "'((\"general.name\" . \"after\")) '(\"sample.u16\")) "
                  "(kill-emacs 0))")
    command = (["emacs", "-Q", "--batch", "-L", "lisp", "-L", "tools", "--eval", expression]
               if runtime == "emacs" else
               [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                "-L", "lisp", "-L", "tools", "--eval", expression])
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=os.getcwd())
    if Path(output).read_bytes() != Path(expected).read_bytes():
        raise SystemExit(f"{runtime}: output differs from b13726")
print("GGUF new metadata replacement and removal match b13726 bytes")
