#!/usr/bin/env python3
"""Compare attention-output type selection with b13726 source rules."""
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
source = (LLAMA / "src/src/llama-quant.cpp").read_text()
rules = (
    "if (arch != LLM_ARCH_FALCON)",
    "if (qs.model.hparams.n_expert == 8)",
    "ftype == LLAMA_FTYPE_MOSTLY_Q3_K_S",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L ) { new_type = GGML_TYPE_Q5_K; }",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M  ) { new_type = GGML_TYPE_Q4_K; }",
    "else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) { new_type = GGML_TYPE_Q4_K; }",
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 attention-output rules")
ftypes = ("q2_K", "q2_K_S", "iq3_xs", "iq3_xxs", "q3_K_S", "q3_K_M", "q3_K_L",
          "iq4_nl", "iq4_xs", "q4_K_S", "q4_K_M", "q5_K_S", "q5_K_M", "iq3_s",
          "iq3_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m", "iq1_s", "iq1_m")
with tempfile.TemporaryDirectory(prefix="nl-quant-attn-output-") as directory:
    temp = Path(directory)
    adapter = temp / "ggml-types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(adapter)], check=True)
    type_data = []
    for row in subprocess.run([str(adapter), "--types"], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines():
        type_id, name, _block, _bytes = row.split("\t")
        type_data.append((int(type_id), name.replace("-", "_")))
    cases = [(type_id, ftype, falcon, experts)
             for type_id, _ in type_data for ftype in range(len(ftypes))
             for falcon in (0, 1) for experts in (0, 1, 4, 8)]
    rng = random.Random(519075)
    for _ in range(2000):
        type_id, _ = rng.choice(type_data)
        cases.append((type_id, rng.randrange(len(ftypes)), rng.randrange(2),
                      rng.choice((0, 1, 2, 4, 8, 16))))
    cpp = temp / "reference.cpp"
    helper = temp / "reference"
    cpp.write_text(
        '#include "ggml.h"\n#include <iostream>\n'
        "enum Ftype { q2_k, q2_k_s, iq3_xs, iq3_xxs, q3_k_s, q3_k_m, q3_k_l, iq4_nl, iq4_xs, q4_k_s, q4_k_m, q5_k_s, q5_k_m, iq3_s, iq3_m, iq2_xxs, iq2_xs, iq2_s, iq2_m, iq1_s, iq1_m };\n"
        "static ggml_type choose(ggml_type new_type, Ftype ftype, bool falcon, int experts) {\n"
        "  if (!falcon) {\n"
        "    if (experts == 8) {\n"
        "      if (ftype == q2_k || ftype == iq3_xs || ftype == iq3_xxs || ftype == q3_k_s || ftype == q3_k_m || ftype == iq4_nl || ftype == q4_k_s || ftype == q4_k_m || ftype == iq3_s || ftype == iq3_m || ftype == iq4_xs) new_type = GGML_TYPE_Q5_K;\n"
        "    } else {\n"
        "      if (ftype == q2_k) new_type = GGML_TYPE_Q3_K;\n"
        "      else if (ftype == iq3_xxs) new_type = GGML_TYPE_IQ3_S;\n"
        "      else if (ftype == q3_k_m) new_type = GGML_TYPE_Q4_K;\n"
        "      else if (ftype == q3_k_l) new_type = GGML_TYPE_Q5_K;\n"
        "      else if (ftype == iq3_m) new_type = GGML_TYPE_Q4_K;\n"
        "    }\n"
        "  } else if (ftype == q3_k_l) new_type = GGML_TYPE_Q4_K;\n"
        "  return new_type;\n}\n"
        "int main() { int type, ftype, falcon, experts; while (std::cin >> type >> ftype >> falcon >> experts) std::cout << (int)choose((ggml_type)type,(Ftype)ftype,falcon,experts) << '\\n'; }\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run([str(helper)], input=request, text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("b13726 returned the wrong number of attention-output results")
    forms = []
    for case, out in zip(cases, expected):
        type_id, ftype, falcon, experts = case
        symbol = next(name for enum_id, name in type_data if enum_id == type_id)
        forms.append(
            f"(let ((actual (nl-llm-quantize-attention-output-adjustment '{symbol} '{ftypes[ftype]} {'t' if falcon else 'nil'} {experts}))) "
            f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
            f"(error \"attention output type=%s ftype=%s falcon=%S experts=%d actual=%S want={int(out)}\" '{symbol} '{ftypes[ftype]} {'t' if falcon else 'nil'} {experts} actual)))")
        quantized = {
            "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
            "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs",
            "iq2_xs", "iq3_xxs", "iq1_s", "iq4_nl", "iq3_s", "iq2_s",
            "iq4_xs", "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "ptq1_0",
        }
        if symbol in quantized:
            falcon_value = "t" if falcon else "nil"
            forms.append(
                f"(let* ((context (list :falcon {falcon_value} :expert-count {experts})) "
                f"(mix (nl-llm-quantize-attention-output-mix-function '{ftypes[ftype]} context)) "
                f"(actual (nl-llm-quantize-resolve-tensor-type \"attn_output.weight\" 'attention_output 'f32 '{symbol} nil nil mix))) "
                f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
                f"(error \"attention output resolver type=%s ftype=%s falcon=%S experts=%d actual=%S want={int(out)}\" '{symbol} '{ftypes[ftype]} {falcon_value} {experts} actual)))")
    scripts = []
    for offset in range(0, len(forms), 500):
        chunk = forms[offset:offset + 500]
        script = temp / f"test-{offset // 500}.el"
        script.write_text("\n".join([";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"] + chunk) + "\n")
        scripts.append(script)
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + [arg for script in scripts for arg in ("-l", str(script))], check=True)
    print(f"attention-output mix PASS cases={len(cases)} per runtime")
