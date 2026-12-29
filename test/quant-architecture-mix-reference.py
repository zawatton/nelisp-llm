#!/usr/bin/env python3
"""Compare b13726 architecture-specific tensor type rules."""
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
    "arch == LLM_ARCH_GLM5_NEXT",
    'name.find("nextn.eh_proj")',
    "arch == LLM_ARCH_MUSE_SPARK",
    "category == TENSOR_CATEGORY_FFN_LATENT || category == TENSOR_CATEGORY_ATTENTION_GATE",
    "arch == LLM_ARCH_RAON1_MINI && (ftype == LLAMA_FTYPE_MOSTLY_Q6_K || ftype == LLAMA_FTYPE_MOSTLY_Q8_0)",
    'name.find("attn_kv_a_mqa.weight")',
)
if any(rule not in source for rule in rules):
    raise SystemExit("could not locate exact b13726 architecture type rules")

def extract_function(text, signature):
    start = text.index(signature)
    brace = text.index("{", start)
    depth = 0
    for pos in range(brace, len(text)):
        depth += (text[pos] == "{") - (text[pos] == "}")
        if depth == 0:
            return text[start:pos + 1]
    raise RuntimeError(f"unterminated function: {signature}")

bpp = extract_function(source, "static double bits_per_weight(")
ftypes = ("q6_K", "q8_0", "q4_K_S", "q4_K_M", "q5_K_S", "q5_K_M", "iq4_xs",
          "iq4_nl", "q3_K_S", "q3_K_M", "q3_K_L", "iq3_xxs", "iq3_xs", "iq3_s",
          "iq3_m", "q2_K", "q2_K_S", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m", "iq1_s", "iq1_m")
categories = ("token_embd", "attention_q", "attention_v", "attention_k", "attention_qkv",
              "attention_kv_b", "attention_output", "attention_gate", "ffn_up", "ffn_gate",
              "ffn_down", "ffn_latent", "output", "other")
names = ("generic.weight", "attn_q_a.weight", "attn_q_b.weight", "nextn.eh_proj.weight",
         "attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight", "ordinary_shexp.weight")
architectures = ("other", "glm5_next", "muse_spark", "raon1_mini")
with tempfile.TemporaryDirectory(prefix="nl-quant-arch-mix-") as directory:
    temp = Path(directory)
    adapter = temp / "ggml-types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I", str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(adapter)], check=True)
    types = []
    for row in subprocess.run([str(adapter), "--types"], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines():
        type_id, name, _block, _bytes = row.split("\t")
        types.append((int(type_id), name.replace("-", "_")))
    cases = []
    # Sweep all candidate/source GGML types over both RAON-preservation modes and names.
    for candidate, _ in types:
        for original, _ in types:
            for ftype in (0, 1):
                for name in names[4:7]:
                    cases.append((candidate, original, ftype, categories.index("other"),
                                  name, architectures.index("raon1_mini")))
    # Sweep every GGML candidate through GLM and Muse architecture/category/name gates.
    for candidate, _ in types:
        for name in names[:4]:
            cases.append((candidate, types[0][0], 2, categories.index("other"),
                          name, architectures.index("glm5_next")))
        for category in range(len(categories)):
            cases.append((candidate, types[0][0], 6, category, names[0],
                          architectures.index("muse_spark")))
    rng = random.Random(116401)
    for _ in range(3000):
        candidate, _ = rng.choice(types)
        original, _ = rng.choice(types)
        cases.append((candidate, original, rng.randrange(len(ftypes)),
                      rng.randrange(len(categories)), rng.choice(names), rng.randrange(len(architectures))))
    cpp = temp / "reference.cpp"
    helper = temp / "reference"
    cpp.write_text(
        '#include "ggml.h"\n#include <iostream>\n#include <string>\n' + bpp + "\n"
        "enum Ftype { q6_k, q8_0, q4_k_s, q4_k_m, q5_k_s, q5_k_m, iq4_xs, iq4_nl, q3_k_s, q3_k_m, q3_k_l, iq3_xxs, iq3_xs, iq3_s, iq3_m, q2_k, q2_k_s, iq2_xxs, iq2_xs, iq2_s, iq2_m, iq1_s, iq1_m };\n"
        "enum Category { token_embd, attention_q, attention_v, attention_k, attention_qkv, attention_kv_b, attention_output, attention_gate, ffn_up, ffn_gate, ffn_down, ffn_latent, output, other };\n"
        "static ggml_type choose(ggml_type type, ggml_type source, Ftype ftype, Category category, const std::string & name, int arch) {\n"
        "  if (arch == 1 && (name.find(\"attn_q_a\") != std::string::npos || name.find(\"attn_q_b\") != std::string::npos || name.find(\"nextn.eh_proj\") != std::string::npos) && type != GGML_TYPE_F32 && type != GGML_TYPE_BF16 && type != GGML_TYPE_F16) return GGML_TYPE_Q8_0;\n"
        "  if (arch == 3 && (ftype == q6_k || ftype == q8_0) && (name.find(\"attn_kv_a_mqa.weight\") != std::string::npos || name.find(\"attn_k_b.weight\") != std::string::npos || name.find(\"attn_v_b.weight\") != std::string::npos)) return source;\n"
        "  if (arch == 2 && (category == ffn_latent || category == attention_gate) && ggml_is_quantized(type) && bits_per_weight(type) < bits_per_weight(GGML_TYPE_Q8_0)) return GGML_TYPE_Q8_0;\n"
        "  return type;\n}\n"
        "int main() { int type, source, ftype, category, arch; std::string name; while (std::cin >> type >> source >> ftype >> category >> name >> arch) std::cout << (int)choose((ggml_type)type,(ggml_type)source,(Ftype)ftype,(Category)category,name,arch) << '\\n'; }\n"
    )
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(helper)], check=True)
    request = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    expected = subprocess.run([str(helper)], input=request, text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(expected) != len(cases):
        raise SystemExit("b13726 returned the wrong number of architecture results")
    symbols = {type_id: name for type_id, name in types}
    forms = []
    quantized = {
        "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q8_1",
        "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "q8_K", "iq2_xxs",
        "iq2_xs", "iq3_xxs", "iq1_s", "iq4_nl", "iq3_s", "iq2_s",
        "iq4_xs", "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "ptq1_0",
    }
    for case, out in zip(cases, expected):
        candidate, original, ftype, category, name, arch = case
        forms.append(
            f"(let ((actual (nl-llm-quantize-architecture-adjustment '{symbols[candidate]} '{symbols[original]} '{ftypes[ftype]} '{categories[category]} {json.dumps(name)} '{architectures[arch]}))) "
            f"(unless (= (car (rassq actual nl-llm-ggml--enum-names)) {int(out)}) "
            f"(error \"architecture candidate=%S source=%S ftype=%S category=%S name=%s arch=%S actual=%S want={int(out)}\" '{symbols[candidate]} '{symbols[original]} '{ftypes[ftype]} '{categories[category]} {json.dumps(name)} '{architectures[arch]} actual)))")
        if symbols[candidate] in quantized:
            forms.append(
                f"(let* ((context (list :source-type '{symbols[original]} :ftype '{ftypes[ftype]} :architecture '{architectures[arch]})) "
                f"(resolved (nl-llm-quantize-resolve-tensor-type {json.dumps(name)} '{categories[category]} '{symbols[original]} '{symbols[candidate]} nil nil "
                f"(nl-llm-quantize-architecture-mix-function context)))) "
                f"(unless (= (car (rassq resolved nl-llm-ggml--enum-names)) {int(out)}) "
                f"(error \"architecture resolver candidate=%S source=%S ftype=%S category=%S name=%s arch=%S actual=%S want={int(out)}\" '{symbols[candidate]} '{symbols[original]} '{ftypes[ftype]} '{categories[category]} {json.dumps(name)} '{architectures[arch]} resolved)))")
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
    print(f"architecture mix PASS cases={len(cases)} per runtime")
