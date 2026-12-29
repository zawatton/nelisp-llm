#!/usr/bin/env python3
"""Compare tensor-name categorization with the exact b13726 helpers."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()


def extract(signature):
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise RuntimeError(f"unterminated function {signature}")


categories = (
    "TENSOR_CATEGORY_TOKEN_EMBD", "TENSOR_CATEGORY_ATTENTION_Q",
    "TENSOR_CATEGORY_ATTENTION_V", "TENSOR_CATEGORY_ATTENTION_K",
    "TENSOR_CATEGORY_ATTENTION_QKV", "TENSOR_CATEGORY_ATTENTION_KV_B",
    "TENSOR_CATEGORY_ATTENTION_OUTPUT", "TENSOR_CATEGORY_ATTENTION_GATE",
    "TENSOR_CATEGORY_FFN_UP", "TENSOR_CATEGORY_FFN_GATE",
    "TENSOR_CATEGORY_FFN_DOWN", "TENSOR_CATEGORY_FFN_LATENT",
    "TENSOR_CATEGORY_OUTPUT", "TENSOR_CATEGORY_OTHER",
)
category_functions = "\n".join(
    extract(signature)
    for signature in (
        "static bool tensor_name_match_token_embd(",
        "static bool tensor_name_match_output_weight(",
        "static tensor_category tensor_get_category(",
        "static bool tensor_is_expert(",
        "static bool category_is_attn_v(",
    )
)

names = [
    "output.weight", "token_embd.weight", "per_layer_token_embd.weight",
    "blk.0.attn_q.weight", "blk.1.attn_k.weight", "blk.2.attn_v.weight",
    "blk.3.attn_qkv.weight", "blk.4.attn_qkv_gate.weight",
    "blk.5.attn_kv_b.weight", "blk.6.attn_output.weight",
    "blk.7.attn_gate.weight", "blk.8.ffn_up.weight", "blk.9.ffn_gate.weight",
    "blk.10.ffn_down.weight", "blk.11.ffn_latent.weight", "ordinary.weight",
    "x.attn_qkv.weight.suffix", "x.attn_kv_b.weight.suffix",
    "x.attn_v.weight.suffix", "x.attn_k.weight.suffix", "x.attn_q.weight.suffix",
    "x.attn_output.weight.suffix", "x.ffn_up.extra", "x.ffn_gate.extra",
    "x.ffn_latent.extra", "x.attn_gate.weight.suffix", "x.ffn_down.extra",
    "blk.1.ffn_up_exps.weight", "blk.2.ffn_up_chexps.weight",
    "BLK.1.ATTN_Q.WEIGHT", "Token_embd.weight", "OUTPUT.WEIGHT",
    "x.attn_qkv_gate.weight-and-attn_v.weight", "x.ffn_gate-and-ffn_up",
]
selectors = (
    "attn_qkv.weight", "attn_qkv_gate.weight", "attn_kv_b.weight",
    "attn_v.weight", "attn_k.weight", "attn_q.weight", "attn_output.weight",
    "ffn_up", "ffn_gate", "ffn_latent", "attn_gate.weight", "ffn_down",
    "_exps.", "_chexps.", "other",
)
rng = random.Random(561739)
for index in range(800):
    selector = rng.choice(selectors)
    prefix = rng.choice(("", "blk.0.", "blk.17.", "prefix/", "x_"))
    suffix = rng.choice(("", ".weight", ".bias", "_exps.weight", "-tail"))
    names.append(prefix + selector + suffix)
    if index % 4 == 0:
        names.append(f"blk.{rng.randrange(128)}.unrelated_{rng.randrange(10000)}.weight")

with tempfile.TemporaryDirectory(prefix="nl-quant-category-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n#include <string>\n#include <cstring>\n"
        "enum tensor_category { " + ", ".join(categories) + " };\n"
        + category_functions
        + "\nint main() { std::string name; while (std::getline(std::cin, name)) {\n"
        "  auto category = tensor_get_category(name);\n"
        "  std::cout << category << ' ' << tensor_is_expert(name) << ' '\n"
        "<< category_is_attn_v(category) << '\\n'; } }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    result = subprocess.run(
        [str(exe)], input="".join(name + "\n" for name in names), text=True,
        capture_output=True, check=True,
    ).stdout.splitlines()
    expected = [tuple(map(int, row.split())) for row in result]
    if len(expected) != len(names):
        raise SystemExit("reference returned the wrong number of tensor categories")

    def elisp_string(value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    script = temp / "test.el"
    rows = " ".join(
        f"({elisp_string(name)} {cat} {expert} {attnv})"
        for name, (cat, expert, attnv) in zip(names, expected)
    )
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((name (nth 0 case))\n"
        "         (category (nl-llm-quantize-tensor-category name))\n"
        "         (actual-category (or (cl-position category "
        "nl-llm-quantize--tensor-categories) -1))\n"
        "         (expert (if (nl-llm-quantize-tensor-expert-p name) 1 0))\n"
        "         (attnv (if (nl-llm-quantize-attention-v-category-p category) 1 0)))\n"
        "    (unless (and (= actual-category (nth 1 case)) (= expert (nth 2 case)) "
        "                 (= attnv (nth 3 case)))\n"
        "      (error \"tensor category mismatch for %S: got %S %d %d, expected %S\" "
        "             name category expert attnv (cdr case)))))\n"
        f'(princ "tensor category PASS cases={len(names)}\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
