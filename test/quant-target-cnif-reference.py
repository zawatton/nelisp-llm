#!/usr/bin/env python3
"""Compare CNIF score-pool normalization with the b13726 float32 routine."""
import os
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
struct Item { std::string name; float score; bool wce; };
static void normalize(std::vector<Item> v, float beta, std::vector<float>& out) {
 auto cmp=[](const Item&a,const Item&b){return a.score<b.score || (a.score==b.score && a.name<b.name);};
 auto rank=[&](std::vector<Item> s){std::sort(s.begin(),s.end(),cmp);size_t n=s.size();if(n==1){for(auto&x:s)for(size_t i=0;i<out.size();++i)if(i==std::stoul(x.name.substr(1)))out[i]=1.0f;return;}for(size_t i=0;i<n;){size_t j=i+1;while(j<n&&std::abs(s[j].score-s[i].score)<=1e-6f)++j;float p=0.5f*(float)(i+j-1)/(float)(n-1);float factor=std::exp(beta*(2.0f*p-1.0f));for(size_t k=i;k<j;++k)out[std::stoul(s[k].name.substr(1))]=factor;i=j;}};
 if(v.size()<8){rank(v);return;} std::sort(v.begin(),v.end(),cmp);size_t n=v.size(),mid=n/2;float med=n%2?v[mid].score:0.5f*(v[mid-1].score+v[mid].score);std::vector<float>d;for(auto&x:v)d.push_back(std::abs(x.score-med));std::sort(d.begin(),d.end());float mad=n%2?d[mid]:0.5f*(d[mid-1]+d[mid]);if(mad<=1e-6f){rank(v);return;}float inv=1.0f/(1.4826f*mad+1e-6f);for(auto&x:v){float z=std::clamp((x.score-med)*inv,-4.0f,4.0f);out[std::stoul(x.name.substr(1))]=std::exp(beta*std::tanh(0.8f*z));}}
int main(){int cases;std::cin>>cases;while(cases--){int n;std::cin>>n;std::vector<Item>items(n),mse,wce;std::vector<float>out(n,1.0f);for(auto&x:items){int w;std::cin>>x.name>>x.score>>w;x.wce=w;if(w)wce.push_back(x);else mse.push_back(x);}normalize(mse,0.40f,out);normalize(wce,0.25f,out);for(float x:out){uint32_t bits;std::memcpy(&bits,&x,4);std::cout<<bits<<' ';}std::cout<<'\n';}}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

cases = []
for seed in (11, 29, 7851, 657520, 987654321, 0, 1, 2, 3, 4,
             5, 7, 17, 33, 64, 100, 4099, 2581, 918273, 314159,
             271828, 1234567, 8675309, 424242, 20250308):
    rng = random.Random(seed)
    for _ in range(40):
        count = rng.choice((0, 1, 2, 7, 8, 9, 13, 17, 31))
        style = rng.randrange(5)
        items = []
        for index in range(count):
            if style == 0:
                score = f32(0.5)
            elif style == 1:
                score = f32(index % 3 / 2.0)
            elif style == 2:
                score = f32(rng.choice((0.0, 0.2, 0.4, 0.6, 0.8, 1.0)))
            else:
                score = f32(rng.uniform(-2.0, 2.0))
            items.append((f"t{index}", score, bool(rng.randrange(2))))
        cases.append(items)

with tempfile.TemporaryDirectory(prefix="nl-quant-cnif-") as temp:
    temp = Path(temp)
    cpp = temp / "cnif.cpp"
    exe = temp / "cnif"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    "-ffp-contract=off", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for items in cases:
        fields = [str(len(items))]
        for name, score, wce in items:
            fields.extend((name, repr(score), str(int(wce))))
        records.append(" ".join(fields))
    expected = [[int(bits) for bits in line.split()] for line in subprocess.run(
        [str(exe)], input="\n".join(records)+"\n", text=True,
        stdout=subprocess.PIPE, check=True).stdout.splitlines()]
    forms = []
    for case_index, (items, want_bits) in enumerate(zip(cases, expected)):
        item_forms = " ".join(
            f"(list :name {json.dumps(name)} :score (nl-llm-quantize--round-f32 {score!r}) "
            f":wce {'t' if wce else 'nil'})" for name, score, wce in items)
        expected_values = [struct.unpack("<f", struct.pack("<I", bits))[0]
                           for bits in want_bits]
        values = " ".join(repr(value) for value in expected_values)
        forms.append(
            f"(let* ((actual (nl-llm-quantize-target-cnif-scales (list {item_forms}))) "
            f"(want (vector {values}))) "
            f"(unless (and (= (length actual) (length want)) "
            f"(cl-loop for pair in actual for expected across want always "
            f"(= (cdr pair) expected))) "
            f"(error \"CNIF case {case_index}: got=%S want=%S\" actual want)))")
    command = [os.environ.get("EMACS", "emacs"), "-Q", "--batch",
               "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
               "-l", str(ROOT / "tools/quantize.el")]
    nelisp = [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
              "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
              "-l", str(ROOT / "tools/quantize.el")]
    for label, runtime in (("Emacs", command), ("NeLisp", nelisp)):
        for start in range(0, len(forms), 20):
            script = temp / f"cnif-{label}-{start}.el"
            script.write_text(";;; -*- lexical-binding: t; -*-\n" +
                              "\n".join(forms[start:start + 20]) +
                              f'\n(princ "CNIF PASS chunk={start//20 + 1}\\n")\n')
            subprocess.run(runtime + ["-l", str(script)], check=True)
