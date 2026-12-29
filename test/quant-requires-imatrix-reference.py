#!/usr/bin/env python3
"""Compare the Lisp required-imatrix predicate with all b13726 GGML types."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
lib = llama / "build/bin"
with tempfile.TemporaryDirectory(prefix="nl-requires-imatrix-") as directory:
    helper = Path(directory) / "quant-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-I", str(llama / "src/ggml/include"),
        str(root / "test/quant-reference.c"), "-L", str(lib), "-lggml-base",
        f"-Wl,-rpath,{lib}", "-o", str(helper),
    ], check=True)
    types = subprocess.run([str(helper), "--types"], text=True,
                           stdout=subprocess.PIPE, check=True).stdout.splitlines()
    expected = {}
    for row in subprocess.run([str(helper), "--requires-imatrix"], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines():
        type_id, required = row.split("\t")
        expected[int(type_id)] = required == "1"
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for row in types:
        type_id, name, _block, _size = row.split("\t")
        want = "t" if expected[int(type_id)] else "nil"
        forms.append(
            f"(unless (eq (and (nl-llm-ggml-quantize-requires-imatrix '{name}) t) {want}) "
            f"(error \"type={name} id={type_id} required-imatrix mismatch\"))")
        if expected[int(type_id)]:
            forms.append(
                f"(unless (condition-case nil "
                f"(progn (nl-llm-ggml-encode '{name} (make-vector {int(_block)} 0.0)) nil) "
                f"(error t)) (error \"type={name} id={type_id} accepted missing imatrix\"))")
    required = sum(expected.values())
    forms.append(f'(princ "requires imatrix PASS types={len(types)} missing-matrix-rejections={required}\\n")')
    script = Path(directory) / "requires-imatrix.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
