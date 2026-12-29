#!/usr/bin/env python3
"""Compare Q4_K_S attention-v and FFN-down adjustments to b13726."""
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
attention = "else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S && qs.i_attention_wv < 4) { new_type = GGML_TYPE_Q5_K; }"
down = "else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S && arch != LLM_ARCH_FALCON && i_layer < n_layer/8) { new_type = GGML_TYPE_Q5_K; }"
if attention not in source or down not in source:
    raise SystemExit("could not locate exact b13726 Q4_K_S adjustment rules")

categories = ("attention_v", "attention_qkv", "attention_kv_b", "ffn_down", "other")
cases = []
for count in range(257):
    layers = {0, 1, 2, 3, 4, count // 8 - 1, count // 8,
              count // 2, count - 1, count}
    for layer in sorted(layer for layer in layers if layer >= 0):
        for falcon in (0, 1):
            for category in categories:
                cases.append((category, layer, count, falcon))
rng = random.Random(428681)
for _ in range(2500):
    count = rng.randrange(0, 1000)
    cases.append((rng.choice(categories), rng.randrange(count + 1), count, rng.randrange(2)))

with tempfile.TemporaryDirectory(prefix="nl-quant-q4ks-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Category { attention_v, attention_qkv, attention_kv_b, ffn_down, other };\n"
        "enum Type { Q4_K, Q5_K };\n"
        "static Type select(Category category, int layer, int count, bool falcon) {\n"
        "  Type new_type = Q4_K;\n"
        "  if ((category == attention_v || category == attention_qkv || category == attention_kv_b) && layer < 4)\n"
        "    new_type = Q5_K;\n"
        "  else if (category == ffn_down && !falcon && layer < count / 8)\n"
        "    new_type = Q5_K;\n"
        "  return new_type;\n}\n"
        "int main() { int cat, layer, count, falcon; while (std::cin >> cat >> layer >> count >> falcon) "
        "std::cout << select((Category)cat, layer, count, falcon) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(f"{categories.index(cat)} {layer} {count} {falcon}\n"
                     for cat, layer, count, falcon in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of Q4_K_S results")
    rows = " ".join(
        f"({categories.index(cat)} {layer} {count} {falcon} {'q5_K' if int(type_id) else 'q4_K'})"
        for (cat, layer, count, falcon), type_id in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((category (nth (nth 0 case) "
        "'(attention_v attention_qkv attention_kv_b ffn_down other)))\n"
        "         (actual (nl-llm-quantize-q4-k-s-layer-adjustment\n"
        "                  category (nth 1 case) (nth 2 case) (= (nth 3 case) 1))))\n"
        "    (unless (eq actual (nth 4 case))\n"
        "      (error \"Q4_K_S layer mismatch: %S got=%S\" case actual))))\n"
        f'(princ "Q4_K_S mix PASS cases={len(cases)}\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
