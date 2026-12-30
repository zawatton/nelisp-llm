#!/usr/bin/env python3
"""Compare target tensor priority boosts with b13726 source expressions."""
import json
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
#include <string>
#include <vector>
struct Candidate { float bpw,error; };
struct Tensor {std::string name;uint64_t elements;float boost;bool probed;std::vector<Candidate> candidates;};
int main(){int n;std::cin>>n;while(n--){uint64_t budget;bool tied;int count;std::cin>>budget>>tied>>count;std::vector<Tensor>ts(count);uint64_t total=0;for(auto&t:ts){int has;int c;std::cin>>t.name>>t.elements>>has>>t.boost>>t.probed>>c;total+=t.elements;t.candidates.resize(c);for(auto&x:t.candidates)std::cin>>x.bpw>>x.error;}double global=total?8.0*(double)budget/(double)total:0.0;for(auto&t:ts){if(t.probed)continue;if(t.name.find("ffn_down.weight")!=std::string::npos){if(global<2.2){for(auto&c:t.candidates)c.error=(float)(c.error*(1.0+std::pow(2.0,3.0-(double)c.bpw)));}else t.boost=6.0f;}else if(t.name=="output.weight")t.boost=3.0f;else if(t.name.find("attn_v")!=std::string::npos)t.boost=1.25f;else if(tied&&t.name=="token_embd.weight"&&global>=2.2){double share=(double)t.elements/(double)total;t.boost=(float)(share<=.10?2.5:std::max(1.25,2.5*(1.0-3.0*(share-.10))));}}std::cout<<std::setprecision(17)<<global<<" "<<ts.size();for(auto&t:ts){std::cout<<" "<<std::setprecision(9)<<t.boost<<" "<<t.candidates.size();for(auto&c:t.candidates)std::cout<<" "<<std::setprecision(9)<<c.error;}std::cout<<"\n";}}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

def fixed_case(budget, tied):
    rows = []
    names = ("blk.0.ffn_down.weight", "output.weight", "blk.0.attn_v.weight",
             "token_embd.weight", "regular.weight")
    elements = (100, 200, 300, 100, 300)
    for i, (name, size) in enumerate(zip(names, elements)):
        rows.append((name, size, (1.25 if i % 2 else 1.0), i == 1,
                     [(1.5, 8.0+i), (2.5, 4.0+i), (4.5, 1.0+i)]))
    return budget, tied, rows

cases = [fixed_case(budget, tied) for budget in (274, 275, 300, 150) for tied in (False, True)]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        rows = []
        for i in range(rng.randrange(0, 17)):
            names = [f"blk.{i}.ffn_down.weight", f"blk.{i}.ffn_down_exps.weight",
                     f"blk.{i}.attn_v.weight", f"ordinary.{i}.weight"]
            if i == 0:
                names.append("output.weight")
            if i == 1:
                names.append("token_embd.weight")
            name = rng.choice(names)
            count = rng.randrange(1, 8)
            candidates = [(f32(rng.choice((1.5, 2.0, 2.5, 3.0, 4.5,
                                           rng.uniform(0.5, 8.0)))),
                           f32(rng.choice((0.0, 1.0, 5.0, rng.uniform(0.01, 20.0)))))
                          for _ in range(count)]
            rows.append((name, rng.randrange(1, 5000), f32(rng.choice((1.0, 1.25, 2.5))),
                         bool(rng.randrange(7) == 0), candidates))
        total = sum(row[1] for row in rows)
        budget = rng.choice((0, max(0, round(total*2.2/8)),
                             round(total*2.2/8)+1, rng.randrange(0, max(1, total*2))))
        cases.append((budget, bool(rng.randrange(2)), rows))

with tempfile.TemporaryDirectory(prefix="nl-quant-target-boost-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "boost-reference.cpp", temp / "boost-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for budget, tied, rows in cases:
        fields = [str(budget), str(int(tied)), str(len(rows))]
        for name, elements, boost, probed, candidates in rows:
            fields.extend((name, str(elements), "1", repr(boost), str(int(probed)), str(len(candidates))))
            for bpw, error in candidates:
                fields.extend((repr(bpw), repr(error)))
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((budget, tied, rows), answer) in enumerate(zip(cases, expected)):
        fields = answer.split(); global_bpw = float(fields[0]); count = int(fields[1]); pos = 2
        expected_rows = []
        input_rows = []
        probed_names = []
        for name, elements, boost, probed, candidates in rows:
            new_boost = f32(float(fields[pos])); candidate_count = int(fields[pos+1]); pos += 2
            errors = [f32(float(value)) for value in fields[pos:pos+candidate_count]]; pos += candidate_count
            expected_rows.append(f"(list {new_boost!r} (list {' '.join(map(repr, errors))}))")
            input_candidates = " ".join(
                f"(list :bpw (nl-llm-quantize--round-f32 {bpw!r}) "
                f":error (nl-llm-quantize--round-f32 {error!r}))"
                for bpw, error in candidates)
            input_rows.append(f"(list :name {json.dumps(name)} :n-elements {elements} "
                              f":boost (nl-llm-quantize--round-f32 {boost!r}) "
                              f":candidates (list {input_candidates}))")
            if probed:
                probed_names.append(json.dumps(name))
        result_form = f"(nl-llm-quantize-target-apply-boosts (list {' '.join(input_rows)}) "
        result_form += f"{budget} {'t' if tied else 'nil'} (list {' '.join(probed_names)}))"
        expected_form = f"(list {global_bpw!r} (list {' '.join(expected_rows)}))"
        forms.append(f"(let* ((actual {result_form}) "
                     f"(got (list (plist-get actual :global-bpw) "
                     f"(mapcar (lambda (tensor) (list (plist-get tensor :boost) "
                     f"(mapcar (lambda (candidate) (plist-get candidate :error)) "
                     f"(plist-get tensor :candidates)))) (plist-get actual :tensors))))) "
                     f"(unless (equal got {expected_form}) "
                     f"(error \"target boost case {ix}: %S expected=%S\" got {expected_form})))")
    forms.append(f'(princ "TARGET BOOST PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "boost-test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
