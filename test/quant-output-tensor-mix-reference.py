#!/usr/bin/env python3
"""Compare automatic output/tied-embedding type selection with b13726."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
source = (LLAMA / "src/src/llama-quant.cpp").read_text()
for fragment in ("TENSOR_CATEGORY_OUTPUT || (qs.has_tied_embeddings",
                 "nx % qk_k != 0", "GGML_TYPE_Q5_K", "GGML_TYPE_Q6_K"):
    if fragment not in source:
        raise SystemExit(f"missing b13726 output tensor rule: {fragment}")

ftypes = ["q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0",
          "mxfp4_moe", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
          "iq1_s", "iq1_m", "tq1_0", "tq2_0", "ptq1_0", "q2_k", "q2_k_s",
          "iq3_xxs", "iq3_s", "iq3_m", "q3_k", "q3_k_s", "q3_k_m", "q3_k_l",
          "iq3_xs", "iq4_nl", "iq4_xs", "q4_k", "q4_k_s", "q4_k_m",
          "q5_k", "q5_k_s", "q5_k_m", "q6_k", "copy", "f16", "bf16", "f32"]
ftype_ids = {name: index for index, name in enumerate(ftypes)}
columns = (32, 64, 128, 256, 512)

with tempfile.TemporaryDirectory(prefix="nl-quant-output-mix-") as directory:
    temp = Path(directory)
    adapter = temp / "types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(adapter)],
                   check=True)
    types = []
    rows = subprocess.run([str(adapter), "--types"], text=True,
                          stdout=subprocess.PIPE, check=True).stdout.splitlines()
    for row in rows:
        type_id, name, _block, _bytes = row.split("\t")
        types.append((int(type_id), name.replace("-", "_")))

    cpp = temp / "reference.cpp"
    cpp.write_text(
        '#include "ggml.h"\n#include <cstring>\n#include <initializer_list>\n#include <iostream>\n'
        "static const char * modes[] = {" + ",".join(f'\"{x}\"' for x in ftypes) + "};\n"
        "static bool low(const char * f) {\n"
        " for (const char * x : {\"iq2_xxs\",\"iq2_xs\",\"iq3_xxs\",\"iq1_s\",\"iq2_s\",\"iq2_m\",\"iq1_m\"}) if (!strcmp(f,x)) return true;\n"
        " return false; }\n"
        "static ggml_type token(ggml_type type, int f) { const char * mode=modes[f];\n"
        " if (!strcmp(mode,\"iq2_xxs\") || !strcmp(mode,\"iq2_xs\") || !strcmp(mode,\"iq1_s\") || !strcmp(mode,\"iq1_m\")) return GGML_TYPE_Q2_K;\n"
        " if (!strcmp(mode,\"iq2_s\") || !strcmp(mode,\"iq2_m\") || !strcmp(mode,\"iq3_xxs\")) return GGML_TYPE_IQ3_S;\n"
        " if (!strcmp(mode,\"tq1_0\") || !strcmp(mode,\"tq2_0\") || !strcmp(mode,\"q2_0\") || !strcmp(mode,\"ptq1_0\")) return GGML_TYPE_Q4_K;\n"
        " return type; }\n"
        "static ggml_type choose(ggml_type type, int f, int falcon, int columns) {\n"
        " const char * mode = modes[f]; int block = ggml_blck_size(type);\n"
        " if (!strcmp(mode,\"mxfp4_moe\")) return GGML_TYPE_Q8_0;\n"
        " if (falcon || columns % block != 0) return GGML_TYPE_Q8_0;\n"
        " if (low(mode)) return GGML_TYPE_Q5_K;\n"
        " return type == GGML_TYPE_Q8_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q6_K; }\n"
        "static ggml_type fallback(ggml_type t) { switch(t) {\n"
        " case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:\n"
        " case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS: return GGML_TYPE_IQ4_NL;\n"
        " case GGML_TYPE_Q2_0: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_TQ1_0:\n"
        " case GGML_TYPE_TQ2_0: case GGML_TYPE_PTQ1_0: return GGML_TYPE_Q4_0;\n"
        " case GGML_TYPE_Q4_K: return GGML_TYPE_Q5_0; case GGML_TYPE_Q5_K: return GGML_TYPE_Q5_1;\n"
        " case GGML_TYPE_Q6_K: return GGML_TYPE_Q8_0; default: return GGML_TYPE_COUNT; } }\n"
        "static ggml_type compatible(ggml_type type, int columns) {\n"
        " if (columns % ggml_blck_size(type) == 0) return type; ggml_type fb=fallback(type);\n"
        " if (fb != GGML_TYPE_COUNT && columns % ggml_blck_size(fb) == 0) return fb;\n"
        " return GGML_TYPE_F16; }\n"
        "int main() { int type,f,falcon,columns; while(std::cin>>type>>f>>falcon>>columns) {\n"
        " ggml_type raw=choose((ggml_type)type,f,falcon,columns);\n"
        " ggml_type token_type=token((ggml_type)type,f);\n"
        " std::cout<<(int)raw<<' '<<(int)compatible(raw,columns)<<' '"
        "<<(int)token_type<<' '<<(int)compatible(token_type,columns)<<'\\n'; } }\n")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(temp / "reference")],
                   check=True)

    quantized = {"q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
                 "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs",
                 "iq2_xs", "iq3_xxs", "iq1_s", "iq4_nl", "iq3_s", "iq2_s", "iq4_xs",
                 "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "ptq1_0"}
    cases = [(tid, fi, falcon, width)
             for tid, name in types if name in quantized
             for fi in range(len(ftypes))
             for falcon in (0, 1) for width in columns]
    request = "".join(f"{tid} {fi} {falcon} {width}\n"
                      for tid, fi, falcon, width in cases)
    expected = [tuple(map(int, line.split())) for line in subprocess.run(
        [str(temp / "reference")], input=request, text=True,
        stdout=subprocess.PIPE, check=True).stdout.splitlines()]
    symbols = {tid: name for tid, name in types}
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for (tid, fi, falcon, width), (raw_out, compatible_out, raw_token, compatible_token) in zip(cases, expected):
        type_name = symbols[tid]
        mode = ftypes[fi]
        arch = "falcon" if falcon else "other"
        forms.append(
            f"(let* ((direct (nl-llm-quantize-output-tensor-adjustment '{type_name} '{mode} '{arch} {width})) "
            f"(resolved (nl-llm-quantize-resolve-tensor-type \"output.weight\" 'output 'f16 '{type_name} nil "
            f"(list :ftype '{mode} :columns {width} :mix-context (list :architecture '{arch}))))) "
            f"(unless (and (eq direct '{symbols[raw_out]}) (eq resolved '{symbols[compatible_out]})) "
            f"(error \"output mix type=%S ftype=%S arch=%S cols=%d direct=%S resolved=%S raw={raw_out} compatible={compatible_out}\" "
            f"'{type_name} '{mode} '{arch} {width} direct resolved)))")
        unaligned_no_fallback = {"q1_0": 128, "q8_K": 256, "nvfp4": 64}
        if (type_name not in unaligned_no_fallback
                or width % unaligned_no_fallback[type_name] == 0):
            forms.append(
                f"(let* ((direct (nl-llm-quantize-token-embedding-adjustment '{type_name} '{mode})) "
                f"(resolved (nl-llm-quantize-resolve-tensor-type \"token_embd.weight\" 'token_embd 'f16 '{type_name} nil "
                f"(list :ftype '{mode} :columns {width} :mix-context (list :architecture '{arch}))))) "
                f"(unless (and (eq direct '{symbols[raw_token]}) (eq resolved '{symbols[compatible_token]})) "
                f"(error \"token mix type=%S ftype=%S cols=%d direct=%S resolved=%S raw={raw_token} compatible={compatible_token}\" '{type_name} '{mode} {width} direct resolved)))")
        forms.append(
            f"(let ((resolved (nl-llm-quantize-resolve-tensor-type \"token_embd.weight\" 'token_embd 'f16 '{type_name} nil "
            f"(list :ftype '{mode} :columns {width} :tied-embeddings t :mix-context (list :architecture '{arch}))))) "
            f"(unless (eq resolved '{symbols[compatible_out]}) "
            f"(error \"tied output mix type=%S ftype=%S arch=%S cols=%d resolved=%S compatible={compatible_out}\" "
            f"'{type_name} '{mode} '{arch} {width} resolved)))")

    scripts = []
    for offset in range(0, len(forms), 500):
        script = temp / f"test-{offset // 500}.el"
        chunk = [";;; -*- lexical-binding: t; -*-"] + forms[offset:offset + 500]
        if offset == 0:
            chunk.append('(princ "output/tied mix PASS chunk\\n")')
        script.write_text("\n".join(chunk) + "\n")
        scripts.append(script)
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")],
    ):
        subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el")] +
                       [arg for script in scripts for arg in ("-l", str(script))], check=True)
    print(f"output and tied-embedding mix PASS cases={len(cases)} x2 per runtime")
