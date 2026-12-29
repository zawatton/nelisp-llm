#!/usr/bin/env python3
"""Compare new metadata options with b13726 gguf_new_metadata.py."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFValueType, GGUFWriter  # noqa: E402

source = "/tmp/gguf-new-meta-source.gguf"
writer = GGUFWriter(source, "test")
writer.add_string("general.name", "before")
writer.add_string("general.description", "keep")
writer.add_uint16("sample.u16", 513)
writer.add_key_value("tokenizer.ggml.tokens", ["<unk>", "<s>", "</s>"],
                     GGUFValueType.ARRAY, GGUFValueType.STRING)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()

config = Path("/tmp/gguf-chat-config.json")
config.write_text(json.dumps({"chat_template": "config template"}))
template_file = Path("/tmp/gguf-chat-template.jinja")
template_file.write_text("file template")
cases = [
    ("general", ["--general-name", "after", "--remove-metadata", "sample.u16", "--force"]),
    ("chat", ["--chat-template", "hello {{ messages }}", "--force"]),
    ("chat-named", ["--chat-template", json.dumps([
        {"name": "default", "template": "default body"},
        {"name": "tool use", "template": "tool body"}]), "--force"]),
    ("chat-config", ["--chat-template-config", str(config), "--force"]),
    ("chat-file", ["--chat-template-file", str(template_file), "--force"]),
    ("special-by-value", ["--special-token", "eos", "</s>", "--force"]),
    ("special-by-id", ["--special-token-by-id", "bos", "1", "--force"]),
]
shim = """import runpy,sys,types
class Bar:
 def __init__(self,*a,**k): pass
 def update(self,*a): pass
 def close(self): pass
m=types.ModuleType('tqdm'); m.tqdm=Bar; sys.modules['tqdm']=m
sys.argv=['gguf_new_metadata.py',*sys.argv[1:]]
runpy.run_path('/tmp/llama-ref/src/gguf-py/gguf/scripts/gguf_new_metadata.py',run_name='__main__')"""
for index, (case, options) in enumerate(cases):
    expected = f"/tmp/gguf-new-meta-reference-{index}.gguf"
    subprocess.run([sys.executable, "-c", shim, source, expected, *options], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for runtime in ("emacs", "nelisp"):
        output = f"/tmp/gguf-new-meta-{runtime}-{index}.gguf"
        Path(output).unlink(missing_ok=True)
        Path(output).write_bytes(b"old output")
        args = ["--new-metadata", source, output, *options]
        quoted = " ".join(json.dumps(arg) for arg in args)
        expression = (f'(progn (load "gguf.el") '
                      f'(nl-llm-gguf-cli-main \'({quoted})) (kill-emacs 0))')
        command = (["emacs", "-Q", "--batch", "-L", "lisp", "-L", "tools", "--eval", expression]
                   if runtime == "emacs" else
                   [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "-L", "tools", "--eval", expression])
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, cwd=os.getcwd())
        if Path(output).read_bytes() != Path(expected).read_bytes():
            raise SystemExit(f"{runtime} {case}: output differs from b13726")
print("GGUF new metadata replacements and special token options match b13726")
