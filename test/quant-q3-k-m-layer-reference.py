#!/usr/bin/env python3
"""Compare Q3_K_M tensor-category adjustments with b13726 rules."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
predicate = re.search(
    r"auto use_more_bits = \[\]\(const int i_layer, const int n_layers\) -> bool \{(.*?)\n    \};",
    source,
    re.S,
)
rules = (
    "ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M) { new_type = qs.i_attention_wv < 2 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K; }",
    "i_layer < n_layer/16 ? GGML_TYPE_Q5_K",
    "ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M ) { new_type = GGML_TYPE_Q4_K; }",
    "ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L",
)
if not predicate or any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 Q3_K_M rules")

categories = ("attention_v", "attention_qkv", "attention_kv_b", "ffn_down", "attention_output", "attention_k", "other")
cases = []
for count in range(129):
    for layer in sorted({0, count // 16 - 1, count // 16, count // 8, count // 2,
                         7 * count // 8, count - 1, count}):
        if layer < 0:
            continue
        for falcon in (0, 1):
            cases.append((categories.index("ffn_down"), layer, count, 0, falcon, 1, 0))
    for cat in ("attention_v", "attention_qkv", "attention_kv_b"):
        for attention_index in range(5):
            for experts in (1, 8):
                for is_70b in (0, 1):
                    cases.append((categories.index(cat), 0, count, attention_index,
                                  0, experts, is_70b))
    for experts in (1, 8):
        for falcon in (0, 1):
            cases.append((categories.index("attention_output"), 0, count, 0,
                          falcon, experts, 0))
    for cat in ("attention_qkv", "attention_k", "other"):
        cases.append((categories.index(cat), 0, count, 0, 0, 1, 0))
    cases.extend((categories.index("attention_k"), 0, count, 0, 0, experts, 0)
                 for experts in (1, 8))

rng = random.Random(306741)
for _ in range(2000):
    count = rng.randrange(0, 500)
    cases.append((rng.randrange(len(categories)), rng.randrange(count + 1), count,
                  rng.randrange(8), rng.randrange(2), rng.choice((1, 2, 4, 8)),
                  rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-q3km-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_qkv, attention_kv_b, ffn_down, attention_output, attention_k, other };\n"
        "enum Type { Q3_K, Q4_K, Q5_K, Q8_0 };\n"
        "static bool use_more_bits(const int i_layer, const int n_layers) {\n"
        + predicate.group(1) + "\n}\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Category c, int layer, int count, int attn_index, bool falcon, int experts, bool is70) {\n"
        "  Type type = Q3_K;\n"
        "  if (attn_v(c)) type = attn_index < 2 ? Q5_K : Q4_K;\n"
        "  else if (c == attention_k && experts == 8) type = Q8_0;\n"
        "  else if (c == ffn_down) type = layer < count/16 ? Q5_K : (!falcon || use_more_bits(layer, count)) ? Q4_K : Q3_K;\n"
        "  else if (c == attention_output && !falcon) type = experts == 8 ? Q5_K : Q4_K;\n"
        "  else if (c == attention_qkv) type = Q4_K;\n"
        "  if (attn_v(c) && is70 && (type == Q3_K || type == Q4_K)) type = Q5_K;\n"
        "  if (attn_v(c) && experts == 8) type = Q8_0;\n"
        "  return type;\n}\n"
        "int main() { int c,l,n,a,f,e,b; while (std::cin >> c >> l >> n >> a >> f >> e >> b) "
        "std::cout << select((Category)c,l,n,a,f,e,b) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of Q3_K_M results")
    types = ("q3_K", "q4_K", "q5_K", "q8_0")
    rows = " ".join(
        "(" + " ".join(map(str, case)) + f" {types[int(type_id)]})"
        for case, type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 0 case) "
        "'(attention_v attention_qkv attention_kv_b ffn_down attention_output attention_k other)))\n"
        "         (actual (nl-llm-quantize-q3-k-m-layer-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (nth 3 case)\n"
        "                  (= (nth 4 case) 1) (nth 5 case) (= (nth 6 case) 1)))\n"
        "         (context (list :ffn-down-index (nth 1 case) :ffn-down-count (nth 2 case)\n"
        "                        :attention-index (nth 3 case) :falcon (= (nth 4 case) 1)\n"
        "                        :expert-count (nth 5 case) :model-70b (= (nth 6 case) 1)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 5 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"blk.0.attn_q.weight\" category 'f16 'q3_K nil\n"
        "                      (list :ftype 'q3_k_m :mix-context context)))))\n"
        "    (unless (eq actual (nth 7 case))\n"
        "      (error \"Q3_K_M adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when resolved\n"
        "      (unless (eq resolved (nth 7 case))\n"
        "        (error \"Q3_K_M resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "Q3_K_M mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
