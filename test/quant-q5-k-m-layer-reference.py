#!/usr/bin/env python3
"""Compare Q5_K_M layer adjustments with b13726 mix rules."""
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
attention = re.search(
    r"else if \(\(ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M \|\| ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M\) &&\s*"
    r"use_more_bits\(qs\.i_attention_wv, qs\.n_attention_wv\)\) \{ new_type = GGML_TYPE_Q6_K; \}",
    source,
)
down = re.search(
    r"else if \(ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M && use_more_bits\(i_layer, n_layer\)\) "
    r"\{ new_type = GGML_TYPE_Q6_K; \}",
    source,
)
if (not predicate or not attention or not down or
        "if (qs.model.hparams.n_expert == 8) {" not in source):
    raise SystemExit("could not locate exact b13726 Q5_K_M mix rules")

categories = ("attention_v", "attention_qkv", "attention_kv_b", "ffn_down", "attention_k", "other")
cases = []
for count in range(257):
    layers = {0, count // 8 - 1, count // 8, count // 2,
              7 * count // 8 - 1, 7 * count // 8, count - 1, count}
    for layer in sorted(layer for layer in layers if layer >= 0):
        for category in categories:
            cases.append((category, layer, count, 1))
rng = random.Random(122801)
for _ in range(2000):
    count = rng.randrange(0, 1000)
    cases.append((rng.choice(categories), rng.randrange(count + 1), count, rng.choice((1, 8))))
cases.extend(("attention_k", layer, 16, expert) for layer in range(16) for expert in (1, 8))

with tempfile.TemporaryDirectory(prefix="nl-quant-q5km-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_qkv, attention_kv_b, ffn_down, attention_k, other };\n"
        "enum Type { Q5_K, Q6_K, Q8_0 };\n"
        "static bool use_more_bits(const int i_layer, const int n_layers) {\n"
        + predicate.group(1) + "\n}\n"
        "static bool category_is_attn_v(Category cat) { return cat == attention_v || "
        "cat == attention_qkv || cat == attention_kv_b; }\n"
        "static Type select(Category category, int layer, int count, int experts) {\n"
        "  Type new_type = Q5_K;\n"
        "  if (category == attention_k && experts == 8) new_type = Q8_0;\n"
        "  else if (category_is_attn_v(category)) {\n"
        "    if (use_more_bits(layer, count)) new_type = Q6_K;\n"
        "  } else if (category == ffn_down && use_more_bits(layer, count)) {\n"
        "    new_type = Q6_K;\n"
        "  }\n"
        "  if (category_is_attn_v(category) && experts == 8) new_type = Q8_0;\n"
        "  return new_type;\n}\n"
        "int main() { int cat, layer, count, experts; while (std::cin >> cat >> layer >> count >> experts) "
        "std::cout << select((Category)cat, layer, count, experts) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(f"{categories.index(cat)} {layer} {count} {experts}\n"
                     for cat, layer, count, experts in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of Q5_K_M results")
    rows = " ".join(
        f"({categories.index(cat)} {layer} {count} {experts} {('q5_K','q6_K','q8_0')[int(type_id)]})"
        for (cat, layer, count, experts), type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 0 case) "
        "'(attention_v attention_qkv attention_kv_b ffn_down attention_k other)))\n"
        "         (actual (nl-llm-quantize-q5-k-m-layer-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (nth 3 case)))\n"
        "         (context (cond\n"
        "                   ((memq category '(attention_v attention_qkv attention_kv_b))\n"
        "                    (list :attention-index (nth 1 case) :attention-count (nth 2 case)\n"
        "                          :expert-count (nth 3 case)))\n"
        "                   ((eq category 'ffn_down)\n"
        "                    (list :ffn-down-index (nth 1 case) :ffn-down-count (nth 2 case)\n"
        "                          :expert-count (nth 3 case)))\n"
        "                   (t (list :expert-count (nth 3 case)))))\n"
        "         (resolved (unless (and (> (nth 3 case) 1) (eq category 'ffn_down))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"blk.0.attn_q.weight\" category 'f16 'q5_K nil\n"
        "                      (list :ftype 'q5_k_m :mix-context context)))))\n"
        "    (unless (eq actual (nth 4 case))\n"
        "      (error \"Q5_K_M layer mismatch: %S got=%S\" case actual))\n"
        "    (when resolved\n"
        "      (unless (eq resolved (nth 4 case))\n"
        "        (error \"Q5_K_M resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "Q5_K_M mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
