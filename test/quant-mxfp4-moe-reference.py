#!/usr/bin/env python3
"""Compare MXFP4_MOE tensor selection with llama.cpp b13726."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
source = (LLAMA / "src/src/llama-quant.cpp").read_text()
for fragment in ('static bool tensor_is_expert(', 'name.find("_exps.")',
                 'name.find("_chexps.")', "LLAMA_FTYPE_MOSTLY_MXFP4_MOE",
                 "GGML_TYPE_MXFP4", "GGML_TYPE_Q8_0"):
    if fragment not in source:
        raise SystemExit(f"missing b13726 MXFP4_MOE rule: {fragment}")

with tempfile.TemporaryDirectory(prefix="nl-quant-mxfp4-moe-") as directory:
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
    cpp = temp / "reference.cpp"
    cpp.write_text(
        '#include "ggml.h"\n#include <iostream>\n#include <string>\n'
        "static bool tensor_is_expert(const std::string & name) {\n"
        ' return name.find("_exps.") != std::string::npos ||\n'
        '        name.find("_chexps.") != std::string::npos; }\n'
        "static ggml_type choose(ggml_type type, bool moe, const std::string & name) {\n"
        " if (!moe) return type;\n"
        " return tensor_is_expert(name) ? GGML_TYPE_MXFP4 : GGML_TYPE_Q8_0; }\n"
        "int main() { int type, moe; std::string name; while (std::cin >> type >> moe >> name) "
        "std::cout << (int)choose((ggml_type)type,moe,name) << '\\n'; }\n")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(temp / "reference")], check=True)
    names = ("blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_chexps.weight",
             "blk.2.ffn_gate.weight", "_exps.", "_chexps.", "EXPS.weight",
             "ordinary.weight", "prefix_exps.suffix_chexps.weight")
    cases = [(candidate, moe, name) for candidate, _ in types
             for moe in (0, 1) for name in names]
    request = "".join(f"{type_id} {moe} {name}\n" for type_id, moe, name in cases)
    expected = subprocess.run([str(temp / "reference")], input=request, text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    symbols = {tid: name for tid, name in types}
    forms = []
    quantized = {
        "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
        "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs",
        "iq2_xs", "iq3_xxs", "iq1_s", "iq4_nl", "iq3_s", "iq2_s",
        "iq4_xs", "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "ptq1_0",
    }
    for (candidate, moe, name), out in zip(cases, expected):
        mode = "mxfp4_moe" if moe else "q4_0"
        forms.append(
            f"(let ((actual (nl-llm-quantize-mxfp4-moe-adjustment '{symbols[candidate]} "
            f"'{mode} {json.dumps(name)}))) "
            f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
            f"(error \"MXFP4_MOE candidate=%S mode=%S name=%s actual=%S want={int(out)}\" "
            f"'{symbols[candidate]} '{mode} {json.dumps(name)} actual)))")
        if not moe or symbols[candidate] in quantized:
            forms.append(
                f"(let* ((context (list :ftype '{mode})) "
                f"(mix (nl-llm-quantize-mix-function-for-ftype '{mode} context)) "
                f"(actual (nl-llm-quantize-resolve-tensor-type {json.dumps(name)} 'other 'f32 '{symbols[candidate]} nil nil mix))) "
                f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
                f"(error \"MXFP4_MOE resolver candidate=%S mode=%S name=%s actual=%S want={int(out)}\" "
                f"'{symbols[candidate]} '{mode} {json.dumps(name)} actual)))")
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
    print(f"MXFP4_MOE mix PASS cases={len(cases)} per runtime")
