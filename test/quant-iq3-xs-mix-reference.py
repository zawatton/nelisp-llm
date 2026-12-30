#!/usr/bin/env python3
"""Compare IQ3_XS category adjustments with b13726 mix rules."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "(ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S) && qs.model.hparams.n_gqa() >= 4",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS) { new_type = GGML_TYPE_IQ3_XXS; }",
    "if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS && i_layer >= n_layer / 8 && i_layer < 7 * n_layer / 8)",
    "ftype == LLAMA_FTYPE_MOSTLY_Q2_K   || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS",
    "if (qs.model.hparams.n_expert == 8)",
    "new_type = GGML_TYPE_Q8_0;",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 IQ3_XS rules")

categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
cases = []
for count in range(129):
    for layer in sorted({0, count // 8 - 1, count // 8, count // 2,
                         7 * count // 8 - 1, 7 * count // 8, count - 1, count}):
        if layer >= 0:
            for cat in ("ffn_gate", "ffn_up"):
                cases.append((categories.index(cat), layer, count, 1, 1, 0))
for cat in ("attention_q", "attention_k", "attention_v", "attention_qkv", "attention_kv_b"):
    for gqa in (0, 1, 3, 4, 8):
        for experts in (1, 4, 8):
            cases.append((categories.index(cat), 0, 16, gqa, experts, 0))
for falcon in (0, 1):
    for experts in (1, 8):
        cases.append((categories.index("attention_output"), 0, 16, 1, experts, falcon))
rng = random.Random(778241)
for _ in range(3000):
    count = rng.randrange(0, 500)
    cases.append((rng.randrange(len(categories)), rng.randrange(count + 1), count,
                  rng.choice((0, 1, 3, 4, 8)), rng.choice((1, 2, 4, 8)), rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-iq3xs-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "enum Type { iq3_s, iq3_xxs, q4_K, q5_K, q8_0 };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Category c, int layer, int count, int gqa, int experts, bool falcon) {\n"
        "  Type type = iq3_s;\n"
        "  if (attn_v(c)) type = gqa >= 4 ? q4_K : iq3_s;\n"
        "  else if (c == attention_k) type = experts == 8 ? q8_0 : iq3_xxs;\n"
        "  else if (c == attention_q) type = iq3_xxs;\n"
        "  else if ((c == ffn_gate || c == ffn_up) && layer >= count/8 && layer < 7*count/8) type = iq3_xxs;\n"
        "  else if (c == attention_output && !falcon && experts == 8) type = q5_K;\n"
        "  if (attn_v(c) && experts == 8) type = q8_0;\n"
        "  return type;\n}\n"
        "int main() { int c,l,n,g,e,f; while (std::cin >> c >> l >> n >> g >> e >> f) "
        "std::cout << select((Category)c,l,n,g,e,f) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    types = ("iq3_s", "iq3_xxs", "q4_K", "q5_K", "q8_0")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of IQ3_XS results")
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
        "                        :falcon (= (nth 5 case) 1)))\n"
        "         (actual (nl-llm-quantize-iq3-xs-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (nth 3 case) (nth 4 case) (= (nth 5 case) 1)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 4 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 'iq3_s nil\n"
        "                      (list :ftype 'iq3_xs :mix-context context)))))\n"
        "    (unless (eq actual (nth 6 case))\n"
        "      (error \"IQ3_XS adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when (and resolved (not (memq category '(token_embd output))))\n"
        "      (unless (eq resolved (nth 6 case))\n"
        "        (error \"IQ3_XS resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "IQ3_XS mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
