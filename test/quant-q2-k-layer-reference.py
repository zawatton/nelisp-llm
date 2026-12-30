#!/usr/bin/env python3
"""Compare Q2_K and Q2_K_S tensor adjustments with b13726."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "ftype == LLAMA_FTYPE_MOSTLY_Q2_K) { new_type = qs.model.hparams.n_gqa() >= 4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K; }",
    "ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S && qs.model.hparams.n_gqa() >= 4",
    "if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K) { new_type = GGML_TYPE_Q3_K; }",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S) { if (i_layer < n_layer/8) new_type = GGML_TYPE_Q4_K; }",
    "if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K   || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS",
    "if (qs.model.hparams.n_expert == 8)",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 Q2_K/Q2_K_S rules")

categories = ("attention_v", "attention_qkv", "attention_kv_b", "ffn_down", "attention_output", "attention_k", "other")
cases = []
for count in range(129):
    layers = {0, count // 8 - 1, count // 8, count // 2, count - 1, count}
    for layer in sorted(layer for layer in layers if layer >= 0):
        for small in (0, 1):
            for falcon in (0, 1):
                cases.append((categories.index("ffn_down"), layer, count,
                              1, 1, small, falcon))
for category in categories[:3]:
    for gqa in (0, 3, 4, 8):
        for experts in (1, 4, 8):
            for small in (0, 1):
                cases.append((categories.index(category), 0, 16, gqa, experts,
                              small, 0))
for falcon in (0, 1):
    for experts in (1, 8):
        for small in (0, 1):
            cases.append((categories.index("attention_output"), 0, 16,
                          1, experts, small, falcon))
cases.append((categories.index("other"), 0, 16, 1, 1, 0, 0))
cases.extend((categories.index("attention_k"), layer, 16, 1, experts, small, 0)
             for layer in range(16) for experts in (1, 8) for small in (0, 1))
rng = random.Random(341920)
for _ in range(3000):
    count = rng.randrange(0, 500)
    cases.append((rng.randrange(len(categories)), rng.randrange(count + 1), count,
                  rng.choice((0, 1, 2, 4, 8)), rng.choice((1, 2, 4, 8)),
                  rng.randrange(2), rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-q2k-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_qkv, attention_kv_b, ffn_down, attention_output, attention_k, other };\n"
        "enum Type { Q2_K, Q3_K, Q4_K, Q5_K, Q8_0 };\n"
        "static bool attn_v(Category c) { return c == attention_v || c == attention_qkv || c == attention_kv_b; }\n"
        "static Type select(Category c, int layer, int count, int gqa, int experts, bool small, bool falcon) {\n"
        "  Type type = Q2_K;\n"
        "  if (attn_v(c)) { if (!small) type = gqa >= 4 ? Q4_K : Q3_K; else if (gqa >= 4) type = Q4_K; }\n"
        "  else if (c == ffn_down) { if (!small) type = Q3_K; else if (layer < count/8) type = Q4_K; }\n"
        "  else if (c == attention_output && !falcon) { if (!small && experts == 8) type = Q5_K; else if (!small) type = Q3_K; }\n"
        "  else if (c == attention_k && experts == 8) type = Q8_0;\n"
        "  if (attn_v(c) && experts == 8) type = Q8_0;\n"
        "  return type;\n}\n"
        "int main() { int c,l,n,g,e,s,f; while (std::cin >> c >> l >> n >> g >> e >> s >> f) "
        "std::cout << select((Category)c,l,n,g,e,s,f) << '\\n'; }\n"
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
        raise SystemExit("reference returned the wrong number of Q2_K results")
    types = ("q2_K", "q3_K", "q4_K", "q5_K", "q8_0")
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
        "         (context (list :attention-index (nth 1 case) :attention-count (nth 2 case)\n"
        "                        :ffn-down-index (nth 1 case) :ffn-down-count (nth 2 case)\n"
        "                        :gqa-count (nth 3 case) :expert-count (nth 4 case)\n"
        "                        :small (= (nth 5 case) 1) :falcon (= (nth 6 case) 1)))\n"
        "         (actual (nl-llm-quantize-q2-k-layer-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (nth 3 case) (nth 4 case)\n"
        "                  (= (nth 5 case) 1) (= (nth 6 case) 1)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 4 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 'q2_K nil\n"
        "                      (list :ftype (if (= (nth 5 case) 1) 'q2_k_s 'q2_k)\n"
        "                            :mix-context context)))))\n"
        "    (unless (eq actual (nth 7 case))\n"
        "      (error \"Q2_K adjustment mismatch: %S got=%S\" case actual))\n"
        "    (when resolved\n"
        "      (unless (eq resolved (nth 7 case))\n"
        "        (error \"Q2_K resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "Q2_K mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
