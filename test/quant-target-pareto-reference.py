#!/usr/bin/env python3
"""Compare target candidate Pareto pruning with the b13726 C++ implementation."""
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>
struct Candidate { uint64_t bytes; float error; int type; };
static void simplify(std::vector<Candidate> & candidates) {
  std::sort(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.bytes<b.bytes||(a.bytes==b.bytes&&(a.error<b.error||(a.error==b.error&&a.type<b.type)));});
  candidates.erase(std::unique(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.bytes==b.bytes;}),candidates.end());
  std::vector<Candidate> hull;double min_err=std::numeric_limits<double>::infinity();
  for(const auto&c:candidates)if(c.error<min_err){min_err=c.error;hull.push_back(c);}
  candidates=std::move(hull);if(candidates.size()<3)return;
  std::vector<Candidate> convex;
  auto cross=[](const auto&a,const auto&b,const auto&c){return ((double)b.bytes-(double)a.bytes)*(c.error-a.error)-((double)c.bytes-(double)a.bytes)*(b.error-a.error);};
  for(const auto&c:candidates){while(convex.size()>=2&&cross(convex[convex.size()-2],convex.back(),c)<=1e-12)convex.pop_back();convex.push_back(c);}candidates=std::move(convex);
}
int main(){int n;std::cin>>n;while(n--){int count;std::cin>>count;std::vector<Candidate>c(count);for(auto&x:c)std::cin>>x.bytes>>x.error>>x.type;simplify(c);std::cout<<c.size();for(auto&x:c)std::cout<<" "<<x.bytes<<" "<<std::setprecision(9)<<x.error<<" "<<x.type;std::cout<<"\n";}}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

cases = [
    [],
    [(1, 1.0, 1), (1, 0.5, 8), (2, 0.5, 4), (3, 0.25, 5)],
    [(0, 4.0, 1), (1, 3.0, 2), (2, 2.0, 3), (3, 1.0, 4)],
    [(0, 10.0, 1), (1, 9.0, 2), (2, 7.0, 3), (3, 8.0, 4), (4, 5.0, 5)],
    [(0, 4.0, 1), (1, 3.0, 2), (2, 2.0, 3), (3, 1.0, 4), (4, 0.0, 5)],
]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        row = []
        for _ in range(rng.randrange(0, 31)):
            row.append((rng.randrange(0, 10000), f32(rng.choice((0.0, 1.0, 2.0, 4.0,
                                                                 rng.uniform(0.0, 100.0))),),
                        rng.randrange(0, 40)))
        cases.append(row)

with tempfile.TemporaryDirectory(prefix="nl-quant-target-pareto-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "pareto-reference.cpp", temp / "pareto-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for row in cases:
        records.append(" ".join([str(len(row))] + [str(value) for c in row for value in c]))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, (row, answer) in enumerate(zip(cases, expected)):
        fields = answer.split(); count = int(fields[0]); result = []
        for i in range(count):
            bytes_value, error_value, type_value = fields[1+i*3:4+i*3]
            result.append((int(bytes_value), f32(float(error_value)), int(type_value)))
        input_form = "(list " + " ".join(
            f"(list :bytes {bytes_value} :error (nl-llm-quantize--round-f32 {error!r}) :type {kind})"
            for bytes_value, error, kind in row) + ")"
        expected_form = "(list " + " ".join(
            f"(list :bytes {bytes_value} :error (nl-llm-quantize--round-f32 {error!r}) :type {kind})"
            for bytes_value, error, kind in result) + ")"
        forms.append(f"(let ((actual (nl-llm-quantize-simplify-pareto-candidates {input_form}))) "
                     f"(unless (equal actual {expected_form}) "
                     f"(error \"pareto case {ix}: %S expected=%S\" actual {expected_form})))")
    forms.append(f'(princ "TARGET PARETO PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "pareto-test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
