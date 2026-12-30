#!/usr/bin/env python3
"""Compare dense FFN-down outlier detection with the b13726 target planner."""
import os
import json
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <iostream>
#include <regex>
#include <string>
#include <vector>
struct Tensor { std::string name; double bpw; };
static std::vector<int> outliers(const std::vector<Tensor> & all, double global_bpw) {
    std::vector<int> result;
    if (global_bpw < 2.2) return result;
    std::vector<int> role;
    for (size_t i=0;i<all.size();++i) {
        if (std::regex_match(all[i].name, std::regex("blk\\.[0-9]+\\.ffn_down\\.weight")))
            role.push_back((int)i);
    }
    if (role.size()<8) return result;
    std::vector<double> bpw;
    for (int i:role) bpw.push_back(all[i].bpw);
    std::sort(bpw.begin(),bpw.end());
    const size_t mid=bpw.size()/2;
    const double median=bpw.size()%2 ? bpw[mid] : 0.5*(bpw[mid-1]+bpw[mid]);
    for (int i:role) if (median-all[i].bpw>2.0) result.push_back(i);
    return result;
}
int main(){int count;std::cin>>count;while(count--){double global;int n;std::cin>>global>>n;std::vector<Tensor> v(n);for(auto &t:v)std::cin>>t.name>>t.bpw;auto r=outliers(v,global);std::cout<<r.size();for(int i:r)std::cout<<" "<<i;std::cout<<"\n";}}
'''

def is_role(name):
    if not name.startswith("blk.") or not name.endswith(".ffn_down.weight"):
        return False
    layer = name[4:-len(".ffn_down.weight")]
    return bool(layer) and layer.isascii() and layer.isdecimal()

cases = [
    (2.2, []),
    (2.199999, [("blk.0.ffn_down.weight", 1.0)] * 8),
    (2.2, [(f"blk.{i}.ffn_down.weight", 4.0) for i in range(7)]),
    (2.2, [(f"blk.{i}.ffn_down.weight", 1.0 if i == 0 else 4.0) for i in range(8)]),
    (2.2, [(f"blk.{i}.ffn_down.weight", 2.0 if i == 0 else 4.0) for i in range(8)]),
]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        tensors = []
        for i in range(rng.randrange(0, 41)):
            if rng.randrange(4) == 0:
                name = rng.choice(("blk.0.ffn_down.weight.extra", "blk.x.ffn_down.weight",
                                   "xblk.1.ffn_down.weight", "blk.1.ffn_down.weight"))
            else:
                name = f"blk.{rng.randrange(64)}.ffn_down.weight"
            tensors.append((name, rng.choice((0.0, 1.0, 1.999999, 2.0, 2.1, 4.0,
                                               rng.uniform(0.0, 8.0)))))
        cases.append((rng.choice((0.0, 2.199999, 2.2, 2.200001, 4.0)), tensors))

with tempfile.TemporaryDirectory(prefix="nl-quant-target-dense-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "dense-reference.cpp", temp / "dense-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for global_bpw, tensors in cases:
        records.append(" ".join([repr(global_bpw), str(len(tensors))] +
                                [f"{name} {bpw!r}" for name, bpw in tensors]))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((global_bpw, tensors), answer) in enumerate(zip(cases, expected)):
        fields = list(map(int, answer.split()))
        result = fields[1:]
        tensor_form = "(list " + " ".join(
            f"(list :name {json.dumps(name)} :bpw {bpw!r})" for name, bpw in tensors) + ")"
        expected_form = ("'(" + " ".join(map(str, result)) + ")") if result else "nil"
        forms.append(f"(let ((actual (nl-llm-quantize-target-dense-ffn-down-outliers "
                     f"{tensor_form} {global_bpw!r}))) "
                     f"(unless (equal actual {expected_form}) "
                     f"(error \"dense FFN case {ix}: %S expected=%S\" actual {expected_form})))")
    forms.append(f'(princ "TARGET DENSE FFN PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "dense-test.el"
    script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
