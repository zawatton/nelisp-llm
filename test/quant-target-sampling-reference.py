#!/usr/bin/env python3
"""Compare target tensor row sampling with b13726/libstdc++ behavior."""
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>
static constexpr uint64_t MAGIC=0xeabada55cafed00dULL;
static int64_t sample_count(int64_t n,int64_t rows,int64_t n2,bool acts){double budget=(acts?1.0:0.5)*1024.0*1024.0;double scale=std::clamp(std::sqrt((double)std::max<int64_t>(1,rows)/4096.0),0.5,2.0);double slice=budget*scale/std::max<int64_t>(1,n2);int64_t minr=acts?512:256,maxr=4096;int64_t tr=std::llround(slice/(double)std::max<int64_t>(1,n));tr=std::max<int64_t>(minr,std::min<int64_t>(tr,std::min<int64_t>(rows,maxr)));if(rows<=minr*2)tr=rows;return tr;}
static uint64_t djb2(const std::string&s){uint64_t h=5381;for(unsigned char c:s)h=(h<<5)+h+c;return h?h:MAGIC;}
int main(){int count;std::cin>>count;while(count--){std::string name;int64_t cols,rows,n2;int acts;std::cin>>name>>cols>>rows>>n2>>acts;int64_t tr=sample_count(cols,rows,n2,acts);std::cout<<tr;for(int64_t s=0;s<n2;++s){std::mt19937 rng((uint32_t)(djb2(name)^MAGIC^(uint64_t)s));int64_t limit=std::max<int64_t>(1,std::min<int64_t>(rows,tr));double stride=(double)rows/limit;int64_t off=stride>1.0?std::uniform_int_distribution<int64_t>(0,(int64_t)stride-1)(rng):0;std::vector<int64_t>idx;for(int64_t i=0;i<limit;++i){int64_t r=off+std::llround((double)i*stride);if(r>=rows)break;idx.push_back(r);}std::cout<<' '<<idx.size();for(auto r:idx)std::cout<<' '<<r;}std::cout<<'\n';}}
'''

def main():
    seeds = (11, 29, 7851, 657520, 987654321, 0, 1, 2, 3, 4,
             5, 7, 17, 33, 64, 100, 4099, 2581, 918273, 314159,
             271828, 1234567, 8675309, 424242, 20250308)
    cases = []
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(40):
            name = rng.choice(("blk.0.attn_q.weight", "blk.7.ffn_down.weight",
                               "token_embd.weight", "model.λ.attn_k.weight"))
            cols = rng.choice((1, 32, 64, 256, 1024, 4096))
            rows = rng.choice((1, 127, 255, 256, 511, 512, 513, 999,
                               4096, 8192, 10000, 20000))
            slices = rng.choice((1, 2, 3, 4, 7, 16))
            acts = bool(rng.randrange(2))
            cases.append((name, cols, rows, slices, acts))
    with tempfile.TemporaryDirectory(prefix="nl-quant-sampling-") as td:
        td = Path(td)
        cpp = td / "sample.cpp"
        exe = td / "sample"
        cpp.write_text(SOURCE)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        str(cpp), "-o", str(exe)], check=True)
        records = [str(len(cases))]
        for name, cols, rows, slices, acts in cases:
            records.append(f"{name} {cols} {rows} {slices} {int(acts)}")
        expected = subprocess.run([str(exe)], input="\n".join(records) + "\n",
                                  text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()
        forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
        start = 2
        for i, ((name, cols, rows, slices, acts), line) in enumerate(zip(cases, expected)):
            values = list(map(int, line.split()))
            count = values[0]
            at = 1
            indices = []
            for _ in range(slices):
                n = values[at]
                at += 1
                indices.append(values[at:at+n])
                at += n
            expected_indices = "(" + " ".join(
                "[" + " ".join(map(str, row)) + "]" for row in indices) + ")"
            forms.append(
                f"(let ((actual (nl-llm-quantize-target-sample-rows {json.dumps(name)} {cols} {rows} {slices} {'t' if acts else 'nil'}))) (unless (and (= (plist-get actual :rows-per-slice) {count}) (equal (plist-get actual :indices) '{expected_indices})) (error \"sampling case {i}: got=%S want=%S\" actual '{expected_indices})))")
            if len(forms) - start >= 20:
                script = td / f"samples-{start}.el"
                script.write_text(";;; -*- lexical-binding: t; -*-\n" +
                                  "\n".join(forms[start:]) + "\n")
                forms = forms[:start]
                forms.append(f"(load {json.dumps(str(script))} nil t)")
                start = len(forms)
        if len(forms) > start:
            script = td / "samples-final.el"
            script.write_text(";;; -*- lexical-binding: t; -*-\n" +
                              "\n".join(forms[start:]) + "\n")
            forms.append(f"(load {json.dumps(str(script))} nil t)")
        main = td / "sampling.el"
        main.write_text(";;; -*- lexical-binding: t; -*-\n" + "\n".join(forms) +
                        '\n(princ "SAMPLES PASS\\n")\n')
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(main)], check=True)
            print(f"{label} row sampling pass: {len(cases)} cases; seeds={seeds}")

if __name__ == "__main__":
    main()
