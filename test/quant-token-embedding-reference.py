#!/usr/bin/env python3
"""Compare token embedding type selection with llama.cpp b13726."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
source = (LLAMA / "src/src/llama-quant.cpp").read_text()
for fragment in ("category == TENSOR_CATEGORY_TOKEN_EMBD", "GGML_TYPE_Q2_K",
                 "GGML_TYPE_IQ3_S", "GGML_TYPE_Q4_K"):
    if fragment not in source:
        raise SystemExit(f"missing b13726 token embedding rule: {fragment}")

ftypes = ("iq2_xxs", "iq2_xs", "iq1_s", "iq1_m", "iq2_s", "iq2_m",
          "iq3_xxs", "tq1_0", "tq2_0", "q2_0", "ptq1_0", "q4_0", "q8_0")
with tempfile.TemporaryDirectory(prefix="nl-quant-token-embd-") as directory:
    temp = Path(directory)
    adapter = temp / "types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(adapter)], check=True)
    types = []
    for row in subprocess.run([str(adapter), "--types"], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines():
        type_id, name, _block, _bytes = row.split("\t")
        types.append((int(type_id), name.replace("-", "_")))
    # Ftype enum order is private to this harness; each branch mirrors the
    # corresponding b13726 ftype predicates in llama-quant.cpp.
    cpp = temp / "reference.cpp"
    cpp.write_text(
        '#include "ggml.h"\n#include <iostream>\n'
        "enum F { iq2_xxs, iq2_xs, iq1_s, iq1_m, iq2_s, iq2_m, iq3_xxs, tq1_0, tq2_0, q2_0, ptq1_0, other };\n"
        "static ggml_type choose(ggml_type type, F f, int pin) {\n"
        " if (pin >= 0 && pin < GGML_TYPE_COUNT) return (ggml_type)pin;\n"
        " if (f == iq2_xxs || f == iq2_xs || f == iq1_s || f == iq1_m) return GGML_TYPE_Q2_K;\n"
        " if (f == iq2_s || f == iq2_m || f == iq3_xxs) return GGML_TYPE_IQ3_S;\n"
        " if (f == tq1_0 || f == tq2_0 || f == q2_0 || f == ptq1_0) return GGML_TYPE_Q4_K;\n"
        " return type; }\n"
        "int main() { int type, f, pin; while (std::cin >> type >> f >> pin) std::cout << (int)choose((ggml_type)type,(F)f,pin) << '\\n'; }\n")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(temp / "reference")], check=True)
    ftype_names = ftypes + ("other",)
    cases = [(candidate, fi, pin) for candidate, _ in types
             for fi in range(len(ftype_names)) for pin in [-1] + [tid for tid, _ in types]]
    request = "".join(f"{a} {b} {c}\n" for a, b, c in cases)
    expected = subprocess.run([str(temp / "reference")], input=request, text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    symbols = {tid: name for tid, name in types}
    forms = []
    for (candidate, fi, pin), out in zip(cases, expected):
        overrides = ("nil",) if pin < 0 else (f"'{symbols[pin]}",
                                                json.dumps(symbols[pin]), str(pin))
        for override in overrides:
            form = (f"(let ((actual (nl-llm-quantize-token-embedding-adjustment '{symbols[candidate]} "
                    f"'{ftype_names[fi]} {override}))) "
                    f"(unless (eq actual '{symbols[int(out)]}) "
                    f"(error \"token embedding candidate=%S ftype=%S pin=%S actual=%S want={int(out)}\" "
                    f"'{symbols[candidate]} '{ftype_names[fi]} {override} actual)))")
            forms.append(form)
    scripts = []
    for offset in range(0, len(forms), 500):
        script = temp / f"test-{offset // 500}.el"
        script.write_text("\n".join([";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"] + forms[offset:offset + 500]) + "\n")
        scripts.append(script)
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + [arg for script in scripts for arg in ("-l", str(script))], check=True)
    print(f"token embedding mix PASS cases={len(forms)} per runtime")
