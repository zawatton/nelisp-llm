#!/usr/bin/env python3
"""Compare IQ4_NL/IQ4_XS category adjustments with b13726 rules."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "(ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS) && qs.model.hparams.n_gqa() >= 4",
    "i_layer < n_layer / 8 && (ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS) && !qs.has_imatrix",
    "LLAMA_FTYPE_MOSTLY_IQ4_NL  ||",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 IQ4_NL/IQ4_XS rules")

categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
cases = []
for count in range(129):
    for layer in sorted({0, count // 8 - 1, count // 8, count // 2, count - 1, count}):
        if layer >= 0:
            for type_id in (0, 1):
                for imatrix in (0, 1):
                    cases.append((type_id, categories.index("ffn_down"), layer, count,
                                  1, 1, imatrix, 0))
for category in ("attention_v", "attention_qkv", "attention_kv_b"):
    for gqa in (0, 3, 4, 8):
        for experts in (1, 4, 8):
            for type_id in (0, 1):
                cases.append((type_id, categories.index(category), 0, 16, gqa,
                              experts, 0, 0))
for falcon in (0, 1):
    for experts in (1, 8):
        for type_id in (0, 1):
            cases.append((type_id, categories.index("attention_output"), 0, 16,
                          1, experts, 0, falcon))
rng = random.Random(19562)
for _ in range(2500):
    count = rng.randrange(0, 500)
    cases.append((rng.randrange(2), rng.randrange(len(categories)), rng.randrange(count + 1),
                  count, rng.choice((0, 1, 3, 4, 8)), rng.choice((1, 2, 4, 8)),
                  rng.randrange(2), rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-iq4n-ix-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "enum Type { iq4_nl, iq4_xs, q5_K, q8_0 };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Type type, Category c, int layer, int count, int gqa, int experts, bool imatrix, bool falcon) {\n"
        "  if (attn_v(c)) { if (experts == 8) return q8_0; if (gqa >= 4) return q5_K; }\n"
        "  else if (c == attention_k && experts == 8) return q8_0;\n"
        "  else if (c == ffn_down && !imatrix && layer < count/8) return q5_K;\n"
        "  else if (c == attention_output && !falcon && experts == 8) return q5_K;\n"
        "  return type;\n}\n"
        "int main() { int t,c,l,n,g,e,w,f; while (std::cin >> t >> c >> l >> n >> g >> e >> w >> f) "
        "std::cout << select((Type)t,(Category)c,l,n,g,e,w,f) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    types = ("iq4_nl", "iq4_xs", "q5_K", "q8_0")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of IQ4 results")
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
        "         (type (if (= (nth 0 case) 0) 'iq4_nl 'iq4_xs))\n"
        "         (context (list :layer-index (nth 2 case) :layer-count (nth 3 case)\n"
        "                        :gqa-count (nth 4 case) :expert-count (nth 5 case)\n"
        "                        :has-imatrix (= (nth 6 case) 1) :falcon (= (nth 7 case) 1)))\n"
        "         (actual (nl-llm-quantize-iq4-nl-xs-adjustment\n"
        "                  type category\n"
        "                  (nth 2 case) (nth 3 case) (nth 4 case) (nth 5 case)\n"
        "                  (= (nth 6 case) 1) (= (nth 7 case) 1)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 5 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 type nil\n"
        "                      (list :ftype type :mix-context context)))))\n"
        "    (unless (eq actual (nth 8 case))\n"
        "      (error \"IQ4_NL/IQ4_XS adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when (and resolved (not (memq category '(token_embd output))))\n"
        "      (unless (eq resolved (nth 8 case))\n"
        "        (error \"IQ4_NL/IQ4_XS resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "IQ4_NL/IQ4_XS mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
