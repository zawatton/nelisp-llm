#!/usr/bin/env python3
"""Check user tensor type pin precedence against b13726 target tests."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
REFERENCE_TEST = LLAMA / "build/bin/test-quantize-target"
run = subprocess.run([str(REFERENCE_TEST), "type_flags"], text=True,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
if "type_flags (20 assertion(s))" not in run.stdout or "failures   : 0" not in run.stdout:
    raise SystemExit("b13726 type_flags reference test did not pass")

forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
cases = [
    ("token flag beats matching override", '"token_embd.weight"', "token_embd", "q4_K", "q4_K",
     "'((\"^token_embd\\\\.weight$\" . q5_0))", "'(:token-embedding-type q8_0)", "q8_0"),
    ("output flag beats matching override", '"output.weight"', "output", "q4_K", "q4_K",
     "'((\"^output\\\\.weight$\" . q5_0))", "'(:output-tensor-type q6_K)", "q6_K"),
    ("named token override with token flag", '"per_layer_token_embd.weight"', "token_embd", "q4_K", "q4_K",
     "'((\"per_layer_token_embd\\\\.weight\" . q5_0))", "'(:token-embedding-type q8_0)", "q5_0"),
    ("pure retains default", '"blk.0.attn_q.weight"', "attention", "q4_K", "q4_K",
     "nil", "'(:pure t)", "q4_K"),
    ("non-pure applies mix", '"blk.0.attn_q.weight"', "attention", "q4_K", "q4_K",
     "nil", "nil", "q5_K"),
    ("manual override precedes mix", '"blk.0.attn_q.weight"', "attention", "q4_K", "q4_K",
     "'((\"attn_q\" . q5_0))", "nil", "q5_0"),
    ("target sizing retains source type", '"blk.0.attn_q.weight"', "attention", "f16", "q4_K",
     "'((\"attn_q\" . q5_0))", "'(:target-active t)", "f16"),
    ("unquantizable tensor retains source", '"position_embd.weight"', "other", "f32", "q4_K",
     "nil", "'(:allows-quantization nil)", "f32"),
    ("block fallback applied after mix", '"blk.0.attn_q.weight"', "attention", "f16", "q4_K",
     "nil", "'(:columns 64)", "q5_1"),
    ("unusual width falls back to f16", '"blk.0.attn_q.weight"', "attention", "f16", "q4_K",
     "nil", "'(:pure t :columns 17)", "f16"),
]
for label, tensor, category, source, default, overrides, options, expected in cases:
    mix = "(lambda (_default _name _category) 'q5_K)"
    forms.append(
        f"(unless (eq (nl-llm-quantize-resolve-tensor-type {tensor} '{category} '{source} '{default} "
        f"{overrides} {options} {mix}) '{expected}) (error \"{label}\"))")
forms.append('(princ "tensor pin precedence PASS cases=10; reference type_flags=20 assertions\\n")')

with tempfile.TemporaryDirectory(prefix="nl-quant-pins-") as directory:
    script = Path(directory) / "pins.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")],
    ):
        subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(script)], check=True)
