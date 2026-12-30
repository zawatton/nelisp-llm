#!/usr/bin/env python3
"""Compare target type-pool exclusions with the b13726 GGML type pool."""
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
#include <vector>
static const ggml_type pool[]={GGML_TYPE_IQ1_S,GGML_TYPE_IQ1_M,GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ3_S,GGML_TYPE_IQ4_XS,GGML_TYPE_IQ4_NL,GGML_TYPE_Q2_K,GGML_TYPE_Q3_K,GGML_TYPE_Q4_0,GGML_TYPE_Q4_1,GGML_TYPE_Q4_K,GGML_TYPE_Q5_0,GGML_TYPE_Q5_1,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_Q8_0,GGML_TYPE_F16,GGML_TYPE_BF16};
int main(){int n;std::cin>>n;while(n--){int k;std::cin>>k;std::vector<int> ignored(k);for(auto&x:ignored)std::cin>>x;std::vector<ggml_type> left;for(auto t:pool)if(std::find(ignored.begin(),ignored.end(),(int)t)==ignored.end())left.push_back(t);if(left.empty())std::cout<<"-1\n";else{std::cout<<left.size();for(auto t:left)std::cout<<" "<<ggml_type_name(t);std::cout<<"\n";}}}
'''
POOL_IDS = (19, 29, 16, 17, 22, 18, 21, 23, 20, 10, 11, 2, 3, 12, 6, 7, 13, 14, 8, 1, 30)
cases = [(), POOL_IDS]
cases.extend(tuple(i for j, i in enumerate(POOL_IDS) if j != missing)
             for missing in range(len(POOL_IDS)))
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        ignored = [value for value in POOL_IDS if rng.randrange(4) == 0]
        if rng.randrange(2):
            ignored.extend(rng.choice(POOL_IDS) for _ in range(rng.randrange(0, 8)))
        cases.append(tuple(ignored))

with tempfile.TemporaryDirectory(prefix="nl-quant-target-pool-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "pool-reference.cpp", temp / "pool-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                    str(LLAMA/"src/ggml/include"), str(cpp), "-L", str(LIB), "-lggml-base",
                    f"-Wl,-rpath,{LIB}", "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for ignored in cases:
        records.append(" ".join([str(len(ignored)), *map(str, ignored)]))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, (ignored, answer) in enumerate(zip(cases, expected)):
        fields = answer.split()
        expected_form = "'error" if fields[0] == "-1" else "'(" + " ".join(
            f'"{name.lower()}"' for name in fields[1:]) + ")"
        ignore_form = "(list " + " ".join(map(str, ignored)) + ")"
        forms.append(f"(let ((actual (condition-case nil "
                     f"(nl-llm-quantize-target-type-pool-available {ignore_form}) "
                     f"(error 'error)))) "
                     f"(unless (equal actual {expected_form}) "
                     f"(error \"type pool case {ix}: %S expected=%S\" actual {expected_form})))")
    forms.append(f'(princ "TARGET TYPE POOL PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "pool-test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
