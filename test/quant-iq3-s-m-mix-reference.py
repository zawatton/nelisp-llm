#!/usr/bin/env python3
"""Compare IQ3_S/IQ3_M category adjustments with b13726 rules."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M) { new_type = GGML_TYPE_Q4_K; }",
    "LLAMA_FTYPE_MOSTLY_IQ3_S",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M  ) { new_type = GGML_TYPE_Q4_K; }",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M) { new_type = GGML_TYPE_Q4_K; }",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 IQ3_S/IQ3_M rules")

categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
cases = [(ftype, categories.index(cat), gqa, experts, falcon, is70)
         for ftype in range(2) for cat in categories
         for gqa in (0, 4) for experts in (1, 8)
         for falcon in (0, 1) for is70 in (0, 1)]
rng = random.Random(601473)
for _ in range(2500):
    cases.append((rng.randrange(2), rng.randrange(len(categories)),
                  rng.choice((0, 1, 3, 4, 8)), rng.choice((1, 2, 4, 8)),
                  rng.randrange(2), rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-iq3sm-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "enum Type { iq3_s, q4_K, q5_K, q8_0 };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(int ftype, Category c, int gqa, int experts, bool falcon, bool is70) {\n"
        "  Type type = iq3_s;\n"
        "  if (attn_v(c)) type = (ftype == 1 || gqa >= 4) ? q4_K : iq3_s;\n"
        "  else if (ftype == 1 && c == attention_output) type = !falcon && experts == 8 ? q5_K : falcon ? iq3_s : q4_K;\n"
        "  else if (ftype == 0 && c == attention_output && !falcon && experts == 8) type = q5_K;\n"
        "  else if (ftype == 1 && c == attention_qkv) type = q4_K;\n"
        "  else if (c == attention_k && experts == 8) type = q8_0;\n"
        "  if (attn_v(c) && is70 && type == q4_K) type = q5_K;\n"
        "  if (attn_v(c) && experts == 8) type = q8_0;\n"
        "  return type;\n}\n"
        "int main() { int t,c,g,e,f,b; while (std::cin >> t >> c >> g >> e >> f >> b) "
        "std::cout << select(t,(Category)c,g,e,f,b) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    types = ("iq3_s", "q4_K", "q5_K", "q8_0")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of IQ3_S/IQ3_M results")
    rows = " ".join(
        "(" + " ".join(map(str, case)) + f" {types[int(type_id)]})"
        for case, type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 1 case) "
        "'(token_embd attention_q attention_v attention_k attention_qkv attention_kv_b attention_output attention_gate ffn_up ffn_gate ffn_down ffn_latent output other)))\n"
        "         (type (if (= (nth 0 case) 1) 'iq3_m 'iq3_s))\n"
        "         (context (list :ftype type :gqa-count (nth 2 case) :expert-count (nth 3 case)\n"
        "                        :falcon (= (nth 4 case) 1) :model-70b (= (nth 5 case) 1)))\n"
        "         (actual (nl-llm-quantize-iq3-s-m-adjustment\n"
        "                  type category (nth 2 case)\n"
        "                  (nth 3 case) (= (nth 4 case) 1) (= (nth 5 case) 1)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 3 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 'iq3_s nil\n"
        "                      (list :ftype type :mix-context context)))))\n"
        "    (unless (eq actual (nth 6 case))\n"
        "      (error \"IQ3_S/IQ3_M adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when (and resolved (not (memq category '(token_embd output))))\n"
        "      (unless (eq resolved (nth 6 case))\n"
        "        (error \"IQ3_S/IQ3_M resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "IQ3_S/IQ3_M mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
