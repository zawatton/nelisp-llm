#!/usr/bin/env python3
"""Compare Q3_K_L category adjustments with b13726 mix rules."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) { new_type = GGML_TYPE_Q5_K; }",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L ) { new_type = GGML_TYPE_Q5_K; }",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) { new_type = GGML_TYPE_Q4_K; }",
    "LLAMA_FTYPE_MOSTLY_Q3_K_L || ftype == LLAMA_FTYPE_MOSTLY_IQ3_M",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 Q3_K_L rules")

categories = ("attention_v", "attention_qkv", "attention_kv_b", "attention_output", "ffn_down", "attention_k", "other")
cases = [(category, falcon, experts)
         for category in categories for falcon in (0, 1) for experts in (1, 2, 4, 8)]
rng = random.Random(884013)
for _ in range(1000):
    cases.append((rng.choice(categories), rng.randrange(2), rng.choice((1, 2, 4, 8))))

with tempfile.TemporaryDirectory(prefix="nl-quant-q3kl-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_qkv, attention_kv_b, attention_output, ffn_down, attention_k, other };\n"
        "enum Type { Q3_K, Q4_K, Q5_K, Q8_0 };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Category c, bool falcon, int experts) {\n"
        "  Type type = Q3_K;\n"
        "  if (attn_v(c)) type = Q5_K;\n"
        "  else if (c == attention_output) type = falcon ? Q4_K : Q5_K;\n"
        "  else if (c == attention_qkv) type = Q4_K;\n"
        "  else if (c == attention_k && experts == 8) type = Q8_0;\n"
        "  if (attn_v(c) && experts == 8) type = Q8_0;\n"
        "  return type;\n}\n"
        "int main() { int c,f,e; while (std::cin >> c >> f >> e) "
        "std::cout << select((Category)c,f,e) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(f"{categories.index(cat)} {falcon} {experts}\n"
                     for cat, falcon, experts in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    types = ("q3_K", "q4_K", "q5_K", "q8_0")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of Q3_K_L results")
    rows = " ".join(
        f"({categories.index(cat)} {falcon} {experts} {types[int(type_id)]})"
        for (cat, falcon, experts), type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 0 case) "
        "'(attention_v attention_qkv attention_kv_b attention_output ffn_down attention_k other)))\n"
        "         (actual (nl-llm-quantize-q3-k-l-layer-adjustment\n"
        "                  category (= (nth 1 case) 1) (nth 2 case)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 2 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"blk.0.attn_q.weight\" category 'f16 'q3_K nil\n"
        "                      (list :ftype 'q3_k_l :mix-context\n"
        "                            (list :falcon (= (nth 1 case) 1) :expert-count (nth 2 case)))))))\n"
        "    (unless (eq actual (nth 3 case))\n"
        "      (error \"Q3_K_L adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when resolved\n"
        "      (unless (eq resolved (nth 3 case))\n"
        "        (error \"Q3_K_L resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "Q3_K_L mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
