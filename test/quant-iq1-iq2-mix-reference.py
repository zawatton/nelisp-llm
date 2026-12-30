#!/usr/bin/env python3
"""Compare low-bit IQ1/IQ2 category mixing with b13726 source rules."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S ||",
    "new_type = GGML_TYPE_Q2_K;",
    "new_type = GGML_TYPE_IQ3_S;",
    "if (qs.model.hparams.n_gqa() >= 4 || qs.model.hparams.n_expert >= 4)",
    "else if (qs.model.hparams.n_expert == 8 && category == TENSOR_CATEGORY_ATTENTION_K)",
    "if (qs.i_ffn_down < qs.n_ffn_down/8)",
    "if (qs.model.hparams.n_expert == 8) { new_type = GGML_TYPE_Q5_K; }",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 IQ1/IQ2 mix rules")

types = ("iq2_xxs", "iq2_xs", "iq1_s", "iq2_s", "iq2_m", "iq1_m")
categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
cases = []
for type_id in range(len(types)):
    for cat_id in range(len(categories)):
        for gqa in (0, 1, 3, 4, 8):
            for experts in (0, 1, 2, 4, 8):
                cases.append((type_id, cat_id, gqa, experts, 0, 16))
for count in range(129):
    layers = sorted({0, count // 8 - 1, count // 8, count // 2, count - 1, count})
    for layer in layers:
        if layer < 0:
            continue
        for type_id in range(len(types)):
            for experts in (0, 1, 8):
                cases.append((type_id, categories.index("ffn_down"), 1, experts,
                              layer, count))
rng = random.Random(20260617)
for _ in range(3000):
    count = rng.randrange(0, 500)
    cases.append((rng.randrange(len(types)), rng.randrange(len(categories)),
                  rng.choice((0, 1, 2, 3, 4, 8)), rng.choice((0, 1, 2, 4, 8)),
                  rng.randrange(count + 1), count))

with tempfile.TemporaryDirectory(prefix="nl-quant-low-iq-mix-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "enum Type { iq2_xxs, iq2_xs, iq1_s, iq2_s, iq2_m, iq1_m, q2_K, iq3_s, q4_K, q5_K };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Type type, Category c, int gqa, int experts, int i_down, int n_down) {\n"
        "  if (c == token_embd) return type == iq2_s || type == iq2_m ? iq3_s : q2_K;\n"
        "  if (attn_v(c)) { if (gqa >= 4 || experts >= 4) return q4_K; return type == iq2_s || type == iq2_m ? iq3_s : q2_K; }\n"
        "  if (c == attention_k && experts == 8) return q4_K;\n"
        "  if (c == ffn_down) { if (i_down < n_down/8) return type == iq2_s || type == iq2_m ? iq3_s : q2_K; return type; }\n"
        "  if (c == attention_output) { if (experts == 8) return q5_K; if (type == iq1_s || type == iq1_m) return iq2_xxs; if (type == iq2_s || type == iq2_m) return iq3_s; }\n"
        "  return type;\n}\n"
        "int main() { int t,c,g,e,i,n; while (std::cin >> t >> c >> g >> e >> i >> n) std::cout << select((Type)t,(Category)c,g,e,i,n) << '\\n'; }\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run([str(exe)], input=request, text=True, capture_output=True, check=True).stdout.splitlines()
    names = types + ("q2_K", "iq3_s", "q4_K", "q5_K")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of low-IQ mix results")
    rows = " ".join("(" + " ".join(map(str, case)) + f" {names[int(out)]})"
                    for case, out in zip(cases, expected))
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((type (nth (nth 0 case) '(iq2_xxs iq2_xs iq1_s iq2_s iq2_m iq1_m)))\n"
        "         (category (nth (nth 1 case) '(token_embd attention_q attention_v attention_k attention_qkv attention_kv_b attention_output attention_gate ffn_up ffn_gate ffn_down ffn_latent output other)))\n"
        "         (context (list :type type :gqa-count (nth 2 case) :expert-count (nth 3 case)\n"
        "                        :ffn-down-index (nth 4 case) :ffn-down-count (nth 5 case)))\n"
        "         (actual (nl-llm-quantize-iq1-iq2-mix-adjustment type category (nth 2 case) (nth 3 case) (nth 4 case) (nth 5 case)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 3 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 (if (eq type 'iq2_m) 'q2_K type) nil\n"
        "                      (list :ftype type :mix-context context)))))\n"
        "    (unless (eq actual (nth 6 case)) (error \"low-IQ mix mismatch: %S got=%S\" case actual))\n"
        "    (when (and resolved (not (memq category '(token_embd output))))\n"
        "      (unless (eq resolved (nth 6 case)) (error \"low-IQ resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "low-IQ mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
