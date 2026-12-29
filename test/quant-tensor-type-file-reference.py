#!/usr/bin/env python3
"""Compare tensor-type-file parse acceptance with llama-quantize b13726."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
quantize = llama / "build/bin/llama-quantize"
cases = (
    ("empty file", ""),
    ("single assignment", "blk.0.attn_q.weight=Q4_0"),
    ("several lines", "attn_q=Q4_0\noutput.weight=Q8_0\n"),
    ("tabs and blank lines", "\tattn_q=Q5_0\n\noutput=IQ4_NL\t"),
    ("vertical tab separators", "attn_q=Q4_0\voutput=Q8_0"),
    ("form feed separators", "attn_q=Q4_0\foutput=Q8_0"),
    ("case insensitive type", "attn_q=q5_1"),
    ("duplicate assignment", "attn_q=Q4_0 attn_q=Q5_1"),
    ("regex metacharacters", "blk\\.[0-9]+\\.attn_q=Q4_0"),
    ("first equals separates", "attn_q=Q4_0=Q5_0"),
    ("missing equals", "attn_q"),
    ("empty tensor name", "=Q4_0"),
    ("empty type", "attn_q="),
    ("unknown type", "attn_q=NOT_A_TYPE"),
    ("separated equals", "attn_q =Q4_0"),
    ("malformed later token", "attn_q=Q4_0 broken"),
)
with tempfile.TemporaryDirectory(prefix="nl-tensor-type-file-") as directory:
    temp = Path(directory)
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for number, (label, contents) in enumerate(cases):
        path = temp / f"types-{number}.txt"
        path.write_text(contents)
        output = subprocess.run(
            [str(quantize), "--tensor-type-file", str(path),
             str(temp / "missing-model.gguf"), str(temp / "output.gguf"), "Q4_0"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            check=False).stdout
        reference_accepts = "failed to load model" in output
        if reference_accepts and "parse_tensor_type" in output:
            raise AssertionError(f"ambiguous b13726 parser result for {label}: {output}")
        forms.append(
            f"(let ((accepted (condition-case nil "
            f"(progn (nl-llm-quantize-parse-tensor-type-file {json.dumps(str(path))}) t) "
            f"(error nil)))) "
            f"(unless (eq accepted {'t' if reference_accepts else 'nil'}) "
            f"(error \"tensor-type-file {label} reference=%S lisp=%S\" "
            f"{'t' if reference_accepts else 'nil'} accepted)))")
    forms.append(f'(princ "TENSOR TYPE FILE PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "tensor-type-file.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp"), "-L", str(root / "tools"),
         "-l", str(root / "tools/quantize.el")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(root / "lisp"), "-L", str(root / "tools"),
         "-l", str(root / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
