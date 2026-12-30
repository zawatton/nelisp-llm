#!/usr/bin/env python3
"""Compare Q4_0/Q5_0 FFN-down imatrix safeguards with b13726."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) / "src/src/llama-quant.cpp"
source = SOURCE.read_text()
rules = (
    "else if ((ftype == LLAMA_FTYPE_MOSTLY_Q4_0 || ftype == LLAMA_FTYPE_MOSTLY_Q5_0) && qs.has_imatrix && i_layer < n_layer / 8) {",
    "new_type = ftype == LLAMA_FTYPE_MOSTLY_Q4_0 ? GGML_TYPE_Q4_1 : GGML_TYPE_Q5_1;",
)
if (any(rule not in source for rule in rules) or
        "if (qs.model.hparams.n_expert == 8) {" not in source):
    raise SystemExit("could not locate exact b13726 Q4_0/Q5_0 safeguard")

categories = ("ffn_down", "attention_q", "attention_v", "attention_k", "other")
types = ("q4_0", "q5_0")
cases = []
for count in range(257):
    for layer in sorted({0, count // 8 - 1, count // 8, count // 2, count - 1, count}):
        if layer < 0:
            continue
        for ftype in range(2):
            for imatrix in (0, 1):
                cases.append((ftype, categories.index("ffn_down"), layer, count, imatrix, 1))
for category in categories[1:]:
    for ftype in range(2):
        for imatrix in (0, 1):
            for experts in (1, 8):
                cases.append((ftype, categories.index(category), 0, 16, imatrix, experts))
rng = random.Random(92311)
for _ in range(2000):
    count = rng.randrange(0, 1000)
    cases.append((rng.randrange(2), rng.randrange(len(categories)), rng.randrange(count + 1),
                  count, rng.randrange(2), rng.choice((1, 2, 4, 8))))

with tempfile.TemporaryDirectory(prefix="nl-quant-q450-imatrix-") as directory:
    temp = Path(directory)
    cpp = temp / "reference.cpp"
    exe = temp / "reference"
    cpp.write_text(
        "#include <iostream>\n"
        "enum Type { Q4_0, Q5_0, Q4_1, Q5_1, Q8_0 };\n"
        "enum Category { ffn_down, attention_q, attention_v, attention_k, other };\n"
        "static Type select(Type type, Category cat, int layer, int count, bool has_imatrix, int experts) {\n"
        "  if ((cat == attention_v || cat == attention_k) && experts == 8) return Q8_0;\n"
        "  if (cat == ffn_down && has_imatrix && layer < count/8)\n"
        "    return type == Q4_0 ? Q4_1 : Q5_1;\n"
        "  return type;\n}\n"
        "int main() { int t,c,l,n,w,e; while (std::cin >> t >> c >> l >> n >> w >> e) "
        "std::cout << select((Type)t,(Category)c,l,n,w,e) << '\\n'; }\n"
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)],
        check=True,
    )
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run(
        [str(exe)], input=request, text=True, capture_output=True, check=True
    ).stdout.splitlines()
    names = ("q4_0", "q5_0", "q4_1", "q5_1", "q8_0")
    if len(expected) != len(cases):
        raise SystemExit("reference returned the wrong number of Q4_0/Q5_0 results")
    rows = " ".join(
        f"({ftype} {cat} {layer} {count} {imatrix} {experts} {names[int(result)]})"
        for (ftype, cat, layer, count, imatrix, experts), result in zip(cases, expected)
    )
    script = temp / "test.el"
    script.write_text(
        ";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize-options)\n"
        f"(dolist (case '({rows}))\n"
        "  (let* ((type (nth (nth 0 case) '(q4_0 q5_0)))\n"
        "         (category (nth (nth 1 case) '(ffn_down attention_q attention_v attention_k other)))\n"
        "         (context (list :layer-index (nth 2 case) :layer-count (nth 3 case)\n"
        "                        :has-imatrix (= (nth 4 case) 1) :expert-count (nth 5 case)))\n"
        "         (actual (nl-llm-quantize-q4-q5-0-imatrix-adjustment\n"
        "                  type category (nth 2 case) (nth 3 case) (= (nth 4 case) 1) (nth 5 case)))\n"
        "         (resolved (unless (and (eq category 'ffn_down) (> (nth 5 case) 1))\n"
        "                     (nl-llm-quantize-resolve-tensor-type\n"
        "                      \"weight\" category 'f32 type nil\n"
        "                      (list :ftype type :mix-context context)))))\n"
        "    (unless (eq actual (nth 6 case))\n"
        "      (error \"Q4_0/Q5_0 imatrix mismatch: %S got=%S\" case actual))\n"
        "    (when resolved\n"
        "      (unless (eq resolved (nth 6 case))\n"
        "        (error \"Q4_0/Q5_0 imatrix resolver mismatch: %S got=%S\" case resolved)))))\n"
        f'(princ "Q4_0/Q5_0 imatrix mix/resolver PASS cases={len(cases)} each\\n")\n'
    )
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "tools"),
         "-L", str(ROOT / "lisp"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "tools"), "-L", str(ROOT / "lisp"),
         "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
