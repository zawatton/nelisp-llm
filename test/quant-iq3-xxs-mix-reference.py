#!/usr/bin/env python3
"""Compare IQ3_XXS category adjustments with b13726 mix rules."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) {\n            new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_Q4_K : !qs.has_imatrix ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ3_XXS;",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) { new_type = GGML_TYPE_IQ2_S; }",
    "ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS && !qs.has_imatrix",
    "ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) { new_type = GGML_TYPE_IQ3_S; }",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 IQ3_XXS rules")

categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
cases = []
for count in range(129):
    for layer in sorted({0, count // 8 - 1, count // 8, count // 2,
                         7 * count // 8, count - 1, count}):
        if layer >= 0:
            cases.append((categories.index("ffn_down"), layer, count, 1, 1, 0, 0))
for category in ("attention_q", "attention_k", "attention_v", "attention_qkv", "attention_kv_b"):
    for gqa in (0, 3, 4, 8):
        for experts in (1, 4, 8):
            for imatrix in (0, 1):
                cases.append((categories.index(category), 0, 16, gqa, experts, imatrix, 0))
for falcon in (0, 1):
    for experts in (1, 8):
        cases.append((categories.index("attention_output"), 0, 16, 1, experts, 0, falcon))
rng = random.Random(657823)
for _ in range(3000):
    count = rng.randrange(0, 500)
    cases.append((rng.randrange(len(categories)), rng.randrange(count + 1), count,
                  rng.choice((0, 1, 3, 4, 8)), rng.choice((1, 2, 4, 8)),
                  rng.randrange(2), rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-iq3xxs-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "enum Type { iq3_xxs, iq3_s, iq2_s, q3_K, q4_K, q5_K, q8_0 };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Category c, int layer, int count, int gqa, int experts, bool imatrix, bool falcon) {\n"
        "  Type type = iq3_xxs;\n"
        "  if (attn_v(c)) type = gqa >= 4 ? q4_K : !imatrix ? iq3_s : iq3_xxs;\n"
        "  else if (c == attention_k) type = experts == 8 ? q8_0 : iq2_s;\n"
        "  else if (c == attention_q) type = iq2_s;\n"
        "  else if (c == ffn_down && !imatrix) type = layer < count/8 ? q4_K : q3_K;\n"
        "  else if (c == attention_output && !falcon) type = experts == 8 ? q5_K : iq3_s;\n"
        "  if (attn_v(c) && experts == 8) type = q8_0;\n"
        "  return type;\n}\n"
        "int main() { int c,l,n,g,e,w,f; while (std::cin >> c >> l >> n >> g >> e >> w >> f) "
        "std::cout << select((Category)c,l,n,g,e,w,f) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    types = ("iq3_xxs", "iq3_s", "iq2_s", "q3_K", "q4_K", "q5_K", "q8_0")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of IQ3_XXS results")
    rows = " ".join(
        "(" + " ".join(map(str, case)) + f" {types[int(type_id)]})"
        for case, type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 0 case) "
        "'(token_embd attention_q attention_v attention_k attention_qkv attention_kv_b attention_output attention_gate ffn_up ffn_gate ffn_down ffn_latent output other)))\n"
        "         (context (list :layer-index (nth 1 case) :layer-count (nth 2 case)\n"
        "                        :gqa-count (nth 3 case) :expert-count (nth 4 case)\n"
        "                        :has-imatrix (= (nth 5 case) 1) :falcon (= (nth 6 case) 1)))\n"
        "         (actual (nl-llm-quantize-iq3-xxs-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (nth 3 case) (nth 4 case)\n"
        "                  (= (nth 5 case) 1) (= (nth 6 case) 1)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 4 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 'iq3_xxs nil\n"
        "                      (list :ftype 'iq3_xxs :mix-context context)))))\n"
        "    (unless (eq actual (nth 7 case))\n"
        "      (error \"IQ3_XXS adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when (and resolved (not (memq category '(token_embd output))))\n"
        "      (unless (eq resolved (nth 7 case))\n"
        "        (error \"IQ3_XXS resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "IQ3_XXS mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
