#!/usr/bin/env python3
"""Compare Q4_K_M layer adjustments with the b13726 mix rules."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
match = re.search(
    r"auto use_more_bits = \[\]\(const int i_layer, const int n_layers\) -> bool \{(.*?)\n    \};",
    source,
    re.S,
)
if not match:
    raise SystemExit("could not extract b13726 use_more_bits lambda")
lambda_body = match.group(1)
attn_rule = re.search(
    r"else if \(\(ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M \|\| ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M\) &&\s*"
    r"use_more_bits\(qs\.i_attention_wv, qs\.n_attention_wv\)\) \{ new_type = GGML_TYPE_Q6_K; \}",
    source,
)
down_rule = re.search(
    r"else if \(ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M\) \{\s*"
    r"if \(arch == LLM_ARCH_FALCON\) \{\s*"
    r"new_type = i_layer < n_layer / 16 \? GGML_TYPE_Q6_K : use_more_bits\(i_layer, n_layer\) \? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;\s*"
    r"\} else if \(use_more_bits\(i_layer, n_layer\)\) \{ new_type = GGML_TYPE_Q6_K; \}\s*\}",
    source,
)
if not attn_rule or not down_rule or "if (qs.model.hparams.n_expert == 8) {" not in source:
    raise SystemExit("could not locate exact b13726 Q4_K_M mix branches")

categories = ("attention_v", "attention_qkv", "attention_kv_b", "ffn_down", "attention_k", "other")
cases = []
for count in range(257):
    boundary_layers = {
        0, count // 16 - 1, count // 16, count // 8 - 1, count // 8,
        count // 2, 7 * count // 8 - 1, 7 * count // 8,
        count - 1, count, count + 1,
    }
    for layer in sorted(layer for layer in boundary_layers if layer >= 0):
        for falcon in (0, 1):
            for cat in categories:
                cases.append((cat, layer, count, falcon, 1))
rng = random.Random(701288)
for _ in range(3000):
    count = rng.randrange(0, 1000)
    layer = rng.randrange(0, count + 4)
    cases.append((rng.choice(categories), layer, count, rng.randrange(2), rng.choice((1, 8))))
cases.extend(("attention_k", layer, 16, falcon, expert)
             for layer in range(16) for falcon in (0, 1) for expert in (1, 8))
with tempfile.TemporaryDirectory(prefix="nl-quant-q4km-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_qkv, attention_kv_b, ffn_down, attention_k, other };\n"
        "enum Type { Q4_K, Q5_K, Q6_K, Q8_0 };\n"
        "static bool use_more_bits(int i_layer, int n_layers) {\n"
        + lambda_body + "\n}\n"
        "static bool category_is_attn_v(Category cat) { return cat == attention_v || "
        "cat == attention_qkv || cat == attention_kv_b; }\n"
        "static Type select(Category category, int i_layer, int n_layer, bool falcon, int experts) {\n"
        "  Type new_type = Q4_K;\n"
        "  if (category == attention_k && experts == 8) new_type = Q8_0;\n"
        "  else if (category_is_attn_v(category)) {\n"
        "    if (use_more_bits(i_layer, n_layer)) new_type = Q6_K;\n"
        "  } else if (category == ffn_down) {\n"
        "    if (falcon) new_type = i_layer < n_layer / 16 ? Q6_K : "
        "use_more_bits(i_layer, n_layer) ? Q5_K : Q4_K;\n"
        "    else if (use_more_bits(i_layer, n_layer)) new_type = Q6_K;\n"
        "  }\n"
        "  if (category_is_attn_v(category) && experts == 8) new_type = Q8_0;\n"
        "  return new_type;\n}\n"
        "int main() { int cat, layer, count, falcon, experts; "
        "while (std::cin >> cat >> layer >> count >> falcon >> experts) "
        "std::cout << select((Category)cat, layer, count, falcon, experts) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(f"{categories.index(cat)} {layer} {count} {falcon} {experts}\n"
                     for cat, layer, count, falcon, experts in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of Q4_K_M results")

    symbols = ("q4_K", "q5_K", "q6_K", "q8_0")
    rows = " ".join(
        f"({categories.index(cat)} {layer} {count} {falcon} {experts} {symbols[int(type_id)]})"
        for (cat, layer, count, falcon, experts), type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 0 case) "
        "'(attention_v attention_qkv attention_kv_b ffn_down attention_k other)))\n"
        "         (actual (nl-llm-quantize-q4-k-m-layer-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (= (nth 3 case) 1) (nth 4 case)))\n"
        "         (context (cond\n"
        "                   ((memq category '(attention_v attention_qkv attention_kv_b))\n"
        "                    (list :attention-index (nth 1 case) :attention-count (nth 2 case)\n"
        "                          :falcon (= (nth 3 case) 1) :expert-count (nth 4 case)))\n"
        "                   ((eq category 'ffn_down)\n"
        "                    (list :ffn-down-index (nth 1 case) :ffn-down-count (nth 2 case)\n"
        "                          :falcon (= (nth 3 case) 1) :expert-count (nth 4 case)))\n"
        "                   (t (list :falcon (= (nth 3 case) 1) :expert-count (nth 4 case)))))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 4 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"blk.0.attn_q.weight\" category 'f16 'q4_K nil\n"
        "                      (list :ftype 'q4_k_m :mix-context context)))))\n"
        "    (unless (eq actual (nth 5 case))\n"
        "      (error \"Q4_K_M layer mismatch: %S got=%S\" case actual))\n"
        "    (when resolved\n"
        "      (unless (eq resolved (nth 5 case))\n"
        "        (error \"Q4_K_M resolver mismatch: %S got=%S\" case resolved)))))\n"
        "(let ((mix (nl-llm-quantize-mix-function-for-ftype\n"
        "             'q4_k_m (list :expert-count 2 :ffn-down-index 5\n"
        "                           :ffn-down-count 24))))\n"
        "  (unless (eq (funcall mix 'q4_K \"blk.6.ffn_down.weight\" 'ffn_down) 'q4_K)\n"
        "    (error \"expert FFN-down resolver did not parse blk.6\"))\n"
        "  (unless (eq (funcall mix 'q4_K \"blk.5.ffn_down.weight\" 'ffn_down) 'q6_K)\n"
        "    (error \"expert FFN-down resolver did not parse blk.5\"))\n"
        "  (unless (eq (funcall mix 'q4_K \"dec.blk.5.ffn_down.weight\" 'ffn_down) 'q6_K)\n"
        "    (error \"expert FFN-down resolver did not parse decision-head layer\")))\n"
        f'(princ "Q4_K_M mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
