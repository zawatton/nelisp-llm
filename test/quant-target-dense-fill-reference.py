#!/usr/bin/env python3
"""Compare dense FFN fill-type choice with b13726 GGML type metadata."""
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SOURCE = r'''#include "ggml.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
static const ggml_type types[] = {GGML_TYPE_IQ1_S,GGML_TYPE_IQ1_M,GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ3_S,GGML_TYPE_IQ4_XS,GGML_TYPE_IQ4_NL,GGML_TYPE_Q2_K,GGML_TYPE_Q3_K,GGML_TYPE_Q4_0,GGML_TYPE_Q4_1,GGML_TYPE_Q4_K,GGML_TYPE_Q5_0,GGML_TYPE_Q5_1,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q8_0,GGML_TYPE_F16,GGML_TYPE_BF16};
static bool iq(ggml_type t){return t==GGML_TYPE_IQ1_S||t==GGML_TYPE_IQ1_M||t==GGML_TYPE_IQ2_XXS||t==GGML_TYPE_IQ2_XS||t==GGML_TYPE_IQ2_S||t==GGML_TYPE_IQ3_XXS||t==GGML_TYPE_IQ3_S||t==GGML_TYPE_IQ4_NL||t==GGML_TYPE_IQ4_XS;}
static int rank(ggml_type t){if(t==GGML_TYPE_Q2_K||t==GGML_TYPE_Q3_K||t==GGML_TYPE_Q4_K||t==GGML_TYPE_Q5_K||t==GGML_TYPE_Q6_K)return 0;return iq(t)?1:2;}
static ggml_type fill(double median,const std::vector<int>&ignored){ggml_type result=GGML_TYPE_Q8_0;double bpw=std::numeric_limits<double>::infinity();int r=3;for(auto t:types){if(!ggml_is_quantized(t)||std::find(ignored.begin(),ignored.end(),(int)t)!=ignored.end())continue;double n=(double)ggml_type_size(t)*8.0/(double)ggml_blck_size(t);int q=rank(t);if(n<median)continue;if(n<bpw||(n==bpw&&q<r)){result=t;bpw=n;r=q;}}if(bpw==std::numeric_limits<double>::infinity()&&std::find(ignored.begin(),ignored.end(),(int)result)!=ignored.end())return (ggml_type)-1;return result;}
int main(){int n;std::cin>>n;while(n--){double median;int k;std::cin>>median>>k;std::vector<int>ignored(k);for(auto&i:ignored)std::cin>>i;auto t=fill(median,ignored);std::cout<<(int)t<<" "<<(t<0?"nil":ggml_type_name(t))<<"\n";}}
'''

TYPE_NAMES = ("iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
              "iq4_xs", "iq4_nl", "q2_k", "q3_k", "q4_0", "q4_1", "q4_k",
              "q5_0", "q5_1", "q5_k", "q6_k", "q8_0", "f16", "bf16")
TYPE_IDS = (19, 29, 16, 17, 22, 18, 21, 23, 20, 10, 11, 2, 3, 12, 6, 7, 13, 14, 8, 1, 30)
cases = [(value, ()) for value in (0, 1.5, 1.5625, 2.0625, 2.625, 3.4375,
                                    4.5, 5.0, 6.5625, 8.5, 16.0, 16.0001, 100.0)]
cases.extend(((4.5, (12,)), (4.5, (12, 20)), (2.0, TYPE_IDS),
              (100.0, (8,)), (100.0, (8, 14)), (4.5, (2, 12, 20))))
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        ignored = tuple(TYPE_IDS[i] for i in range(len(TYPE_IDS)) if rng.randrange(5) == 0)
        cases.append((rng.choice((0.0, 1.5625, 2.625, 3.4375, 4.5, 5.0, 8.5,
                                  16.0, 20.0, rng.uniform(0, 20))), ignored))

with tempfile.TemporaryDirectory(prefix="nl-quant-target-fill-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "fill-reference.cpp", temp / "fill-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA/"src/ggml/include"), str(cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for median, ignored in cases:
        records.append(" ".join([repr(median), str(len(ignored)), *map(str, ignored)]))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((median, ignored), answer) in enumerate(zip(cases, expected)):
        _type_id, name = answer.split()
        ignores = "(list " + " ".join(f'"{TYPE_NAMES[TYPE_IDS.index(i)]}"' for i in ignored) + ")"
        expected = "nil" if name == "nil" else f'"{name.lower()}"'
        forms.append(f"(let ((actual (nl-llm-quantize-target-dense-ffn-fill-type "
                     f"{median!r} {ignores})) (expected {expected})) "
                     f"(unless (equal (plist-get actual :type) expected) "
                     f"(error \"dense fill case {ix}: %S expected %S\" actual expected)))")
    forms.append(f'(princ "TARGET DENSE FILL PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "fill-test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
