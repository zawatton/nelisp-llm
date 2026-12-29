#!/usr/bin/env python3
"""Compare the RAON1 Mini type floor with b13726 GGML traits and rules."""
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
SOURCE = LLAMA / "src/src/llama-quant.cpp"
LIB = LLAMA / "build/bin"
source = SOURCE.read_text()
rules = (
    "if (arch == LLM_ARCH_RAON1_MINI && ggml_is_quantized(new_type))",
    "const bool k_4_5 = ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S",
    "const bool low   = ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS",
    "floor_type = k_4_5 ? GGML_TYPE_Q8_0 : low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;",
    'name.find("attn_q_a.weight")',
    'name.find("ssm_g.weight")',
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 RAON1 Mini quantization floor rules")

def extract_function(text, signature):
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for pos in range(brace, len(text)):
        depth += (text[pos] == "{") - (text[pos] == "}")
        if depth == 0:
            return text[start:pos + 1]
    raise RuntimeError(f"unterminated source function: {signature}")

bpp = extract_function(source, "static double bits_per_weight(")
ftypes = ("q4_K_S", "q4_K_M", "q5_K_S", "q5_K_M", "iq4_xs", "iq4_nl",
          "q3_K_S", "q3_K_M", "q3_K_L", "iq3_xxs", "iq3_xs", "iq3_s",
          "iq3_m", "q2_K", "q2_K_S", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
          "iq1_s", "iq1_m")
categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
names = ("generic.weight", "attn_q_a.weight", "attn_q_b.weight", "attn_k_b.weight",
         "attn_kv_a_mqa.weight", "attn_v_b.weight", "shared_shexp.weight", "ssm_g.weight")

with tempfile.TemporaryDirectory(prefix="nl-quant-raon-floor-") as directory:
    temp = Path(directory)
    adapter = temp / "ggml-types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(ROOT / "test/quant-reference.c"),
                    "-L", str(LIB), "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(adapter)], check=True)
    type_rows = subprocess.run([str(adapter), "--types"], text=True,
                               stdout=subprocess.PIPE, check=True).stdout.splitlines()
    type_data = [(int(row.split("\t")[0]), row.split("\t")[1].replace("-", "_"))
                 for row in type_rows]
    cases = []
    for type_id, _ in type_data:
        for ftype in range(len(ftypes)):
            for cat in range(len(categories)):
                cases.append((type_id, ftype, cat, 1, names[0]))
            for name in names[1:]:
                cases.append((type_id, ftype, categories.index("other"), 1, name))
    rng = random.Random(884217)
    for _ in range(3000):
        type_id, _ = rng.choice(type_data)
        cases.append((type_id, rng.randrange(len(ftypes)), rng.randrange(len(categories)),
                      rng.randrange(2), rng.choice(names)))
    cpp = temp / "reference.cpp"
    helper = temp / "reference"
    cpp.write_text(
        '#include "ggml.h"\n#include <iostream>\n#include <string>\n' + bpp + "\n"
        "enum Ftype { q4_k_s, q4_k_m, q5_k_s, q5_k_m, iq4_xs, iq4_nl, q3_k_s, q3_k_m, q3_k_l, iq3_xxs, iq3_xs, iq3_s, iq3_m, q2_k, q2_k_s, iq2_xxs, iq2_xs, iq2_s, iq2_m, iq1_s, iq1_m };\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "static ggml_type choose(ggml_type type, Ftype ftype, Category category, const std::string & name, bool raon) {\n"
        "  if (!raon || !ggml_is_quantized(type)) return type;\n"
        "  const bool k_4_5 = ftype == q4_k_s || ftype == q4_k_m || ftype == q5_k_s || ftype == q5_k_m;\n"
        "  const bool low = ftype == iq4_xs || ftype == iq4_nl || ftype == q3_k_s || ftype == q3_k_m || ftype == q3_k_l || ftype == iq3_xxs || ftype == iq3_xs || ftype == iq3_s || ftype == iq3_m || ftype == q2_k || ftype == q2_k_s || ftype == iq2_xxs || ftype == iq2_xs || ftype == iq2_s || ftype == iq2_m || ftype == iq1_s || ftype == iq1_m;\n"
        "  ggml_type floor_type = GGML_TYPE_COUNT;\n"
        "  if (category == attention_output || category == attention_gate) floor_type = k_4_5 ? GGML_TYPE_Q8_0 : low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;\n"
        "  else if (name.find(\"attn_q_a.weight\") != std::string::npos || name.find(\"attn_q_b.weight\") != std::string::npos || name.find(\"attn_k_b.weight\") != std::string::npos || name.find(\"attn_kv_a_mqa.weight\") != std::string::npos || name.find(\"attn_v_b.weight\") != std::string::npos || name.find(\"_shexp.weight\") != std::string::npos) floor_type = k_4_5 || low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;\n"
        "  else if (category == attention_q || category == attention_k || category == attention_v || name.find(\"ssm_g.weight\") != std::string::npos) floor_type = k_4_5 ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;\n"
        "  if (floor_type != GGML_TYPE_COUNT && bits_per_weight(type) < bits_per_weight(floor_type)) type = floor_type;\n"
        "  return type;\n}\n"
        "int main() { int type, ftype, category, raon; std::string name; while (std::cin >> type >> ftype >> category >> raon >> name) std::cout << (int)choose((ggml_type)type,(Ftype)ftype,(Category)category,name,raon) << '\\n'; }\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    request = "".join(f"{type_id} {ftype} {cat} {raon} {name}\n"
                     for type_id, ftype, cat, raon, name in cases)
    expected = subprocess.run([str(helper)], input=request, text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("b13726 returned the wrong number of RAON1 floor results")
    forms = []
    quantized = {
        "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
        "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs",
        "iq2_xs", "iq3_xxs", "iq1_s", "iq4_nl", "iq3_s", "iq2_s",
        "iq4_xs", "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "ptq1_0",
    }
    for case, out in zip(cases, expected):
        type_id, ftype, cat, raon, name = case
        symbol = next((symbol for enum_id, symbol in type_data if enum_id == type_id), None)
        forms.append(
            f"(let ((actual (nl-llm-quantize-raon1-mini-floor-adjustment '{symbol} '{ftypes[ftype]} '{categories[cat]} {json.dumps(name)} '{'raon1_mini' if raon else 'llama'}))) "
            f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
            f"(error \"RAON floor type=%s ftype=%s category=%s name=%s actual=%S want={int(out)}\" '{symbol} '{ftypes[ftype]} '{categories[cat]} {json.dumps(name)} actual)))")
        if symbol in quantized:
            architecture = "'raon1_mini" if raon else "'llama"
            forms.append(
                f"(let* ((context (list :architecture {architecture})) "
                f"(mix (nl-llm-quantize-raon1-mini-floor-mix-function '{ftypes[ftype]} context)) "
                f"(actual (nl-llm-quantize-resolve-tensor-type {json.dumps(name)} '{categories[cat]} 'f32 '{symbol} nil nil mix))) "
                f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
                f"(error \"RAON floor resolver type=%s ftype=%s category=%s name=%s actual=%S want={int(out)}\" '{symbol} '{ftypes[ftype]} '{categories[cat]} {json.dumps(name)} actual)))")
    scripts = []
    for offset in range(0, len(forms), 500):
        chunk = forms[offset:offset + 500]
        script = temp / f"test-{offset // 500}.el"
        chunk.append(f'(princ "RAON1 Mini floor PASS chunk={offset // 500}\\n")')
        script.write_text("\n".join([";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"] + chunk) + "\n")
        scripts.append(script)
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + [arg for script in scripts for arg in ("-l", str(script))], check=True)
