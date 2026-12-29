#!/usr/bin/env python3
"""Check quantize type parsing against the b13726 ggml type enumeration."""
import os
from pathlib import Path
import json
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
with tempfile.TemporaryDirectory(prefix="nl-quant-options-") as directory:
    helper = Path(directory) / "quant-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    rows = subprocess.run([str(helper), "--types"], text=True,
                          stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-",
             "(require 'nl-llm-quantize-options)"]
    type_by_id = {}
    for row in rows:
        type_id, name, _block, _size = row.split("\t")
        symbol = name.replace("-", "_")
        type_by_id[int(type_id)] = symbol
        forms.append(
            f"(unless (eq (nl-llm-quantize-parse-ggml-type \"{name.upper()}\") "
            f"'{symbol}) (error \"type name {name} mismatch\"))")
        forms.append(
            f"(unless (eq (nl-llm-quantize-parse-target-type \"{type_id}\") "
            f"'{symbol}) (error \"type ordinal {type_id} mismatch\"))")
    for ordinal in range(144):
        expected = f"'{type_by_id[ordinal]}" if ordinal in type_by_id else str(ordinal)
        forms.append(
            f'(unless (equal (nl-llm-quantize-parse-target-type "{ordinal}") {expected}) '
            f'(error "target-exclude ordinal {ordinal} mismatch"))')
    for ordinal in ("144", "999", "-1"):
        forms.append(
            f'(unless (condition-case nil '
            f'(progn (nl-llm-quantize-parse-target-type "{ordinal}") nil) '
            f'(error t)) (error "target-exclude ordinal {ordinal} accepted"))')
    forms.append(
        "(unless (equal (nl-llm-quantize-parse-target-exclude "
        "\"Q4_0,2,Q4_1,3,Q4_0\") '(q4_0 q4_1)) "
        "(error \"target-exclude order/dedup mismatch\"))")
    for value in ("", ",Q4_0", "Q4_0,", "Q4_0, 2", "Q4_0,144"):
        forms.append(
            f'(unless (condition-case nil '
            f'(progn (nl-llm-quantize-parse-target-exclude {json.dumps(value)}) nil) '
            f'(error t)) (error "target-exclude value {value} accepted"))')
    forms.extend([
        "(unless (eq (nl-llm-quantize-tensor-type-override "
        "\"blk.0.attn_q.weight\" '((\"attn_q\" . q4_0) (\"weight\" . q5_0))) 'q4_0) "
        "(error \"first tensor override did not win\"))",
        "(unless (eq (nl-llm-quantize-tensor-type-override "
        "\"blk.0.attn_q.weight\" '((\"weight\" . q5_0) (\"attn_q\" . q4_0))) 'q5_0) "
        "(error \"ordered tensor override did not win\"))",
        "(unless (null (nl-llm-quantize-tensor-type-override "
        "\"Tensor.Name\" '((\"tensor\\\\.name\" . q4_0)))) "
        "(error \"tensor name was unexpectedly case folded\"))",
    ])
    quantize = LLAMA / "build/bin/llama-quantize"
    help_text = subprocess.run([str(quantize), "--help"], text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               check=False).stdout
    ftypes = []
    help_types = help_text.split("allowed quantization types", 1)[-1]
    for line in help_types.splitlines():
        match = re.match(r"\s*(?:(\d+)\s+or\s+)?([A-Z0-9_]+)\s*:", line)
        if match:
            ftypes.append((match.group(2), match.group(1)))
    for name, ordinal in ftypes:
        parsed_name = name
        forms.append(
            f'(unless (equal (plist-get (nl-llm-quantize-parse-ftype "{name.lower()}") '
            f':name) "{parsed_name}") (error "ftype name {name} mismatch"))')
        if ordinal is not None:
            forms.append(
                f'(unless (= (plist-get (nl-llm-quantize-parse-ftype "{ordinal}") :id) '
                f'{ordinal}) (error "ftype ordinal {ordinal} mismatch"))')
    forms.append(f'(princ "quantize option parse PASS ggml-types={len(rows)} target-ordinals=144 ftypes={len(ftypes)}\\n")')
    script = Path(directory) / "options.el"
    script.write_text("\n".join(forms) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"),
                                  "-l", str(script)], check=True)
