#!/usr/bin/env python3
"""Compare target DKL scale selection with b13726 source expressions."""
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>
struct C { std::string type; double error; };
struct T { std::string name,type; std::vector<C> candidates; };
struct P { std::string name,type; double dkl; };
int main(){int n;std::cin>>n;while(n--){int ni,np,ni2;std::cin>>ni;std::vector<T>ts(ni);for(auto&t:ts){int nc;std::cin>>t.name>>t.type>>nc;t.candidates.resize(nc);for(auto&c:t.candidates)std::cin>>c.type>>c.error;}std::cin>>np;std::vector<P>ps(np);for(auto&p:ps)std::cin>>p.name>>p.type>>p.dkl;std::cin>>ni2;std::vector<std::string> ignored(ni2);for(auto&s:ignored)std::cin>>s;std::map<std::pair<std::string,std::string>,double> rows;bool err=false;for(auto&p:ps)if(!rows.emplace(std::make_pair(p.name,p.type),p.dkl).second)err=true;std::vector<std::pair<std::string,double>>scales;std::vector<std::string>unprobed;if(!err)for(auto&t:ts){auto it=rows.find({t.name,t.type});if(it==rows.end()){unprobed.push_back(t.name);continue;}double d=it->second;if(!std::isfinite(d)||d<=0){unprobed.push_back(t.name);continue;}auto c=std::find_if(t.candidates.begin(),t.candidates.end(),[&](const C&x){return x.type==t.type;});if(c==t.candidates.end()){if(std::find(ignored.begin(),ignored.end(),t.type)!=ignored.end()){unprobed.push_back(t.name);continue;}err=true;break;}if(!std::isfinite(c->error)||c->error<=0){err=true;break;}scales.emplace_back(t.name,d/c->error);}if(!scales.empty()&&err){}else if(!ps.empty()&&scales.empty())err=true;std::cout<<(err?"E":"O");if(!err){std::cout<<" "<<scales.size()<<" "<<unprobed.size();for(auto&x:scales)std::cout<<" "<<x.first<<" "<<std::setprecision(17)<<x.second;for(auto&x:unprobed)std::cout<<" "<<x;}std::cout<<"\n";}}
'''

TYPES = ("q2_K", "q4_0", "q4_K", "q8_0", "f16")

def fixed(tensors, probes, ignored=()):
    return tensors, probes, ignored

cases = [
    fixed([("a", "q2_K", [("q2_K", 2.0), ("q4_K", 1.0)]),
           ("b", "q2_K", [("q2_K", 4.0)])],
          [("a", "q2_K", 6.0)]),
    fixed([("a", "q2_K", [("q2_K", 2.0)])], [("missing", "q2_K", 1.0)]),
    fixed([("a", "q2_K", [("q2_K", 2.0)])], [("a", "q4_K", 1.0)]),
    fixed([("a", "q2_K", [("q2_K", 2.0)])], [("a", "q2_K", -1.0)]),
    fixed([("a", "q2_K", [("q4_K", 2.0)])], [("a", "q2_K", 1.0)], ("q2_K",)),
    fixed([("a", "q2_K", [("q2_K", 0.0)])], [("a", "q2_K", 1.0)]),
    fixed([("a", "q2_K", [("q2_K", 2.0)])],
          [("a", "q2_K", 1.0), ("a", "q2_K", 2.0)]),
    fixed([], [("stray", "q2_K", 1.0)]),
]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(60):
        tensors = []
        for i in range(rng.randrange(0, 10)):
            name = f"tensor.{seed}.{i}"
            ptype = rng.choice(TYPES)
            candidates = [(rng.choice(TYPES), rng.choice((0.0, 0.01, 1.0, 10.0,
                                                           rng.uniform(0.01, 12.0))))
                          for _ in range(rng.randrange(0, 6))]
            tensors.append((name, ptype, candidates))
        probes = []
        for name, ptype, _ in tensors:
            if rng.randrange(3):
                probes.append((name, ptype if rng.randrange(4) else rng.choice(TYPES),
                               rng.choice((-1.0, 0.0, 0.1, 1.0, 3.0,
                                           rng.uniform(0.01, 20.0)))))
        if rng.randrange(4) == 0:
            probes.append((f"stray.{seed}", rng.choice(TYPES), rng.uniform(0.1, 3.0)))
        ignored = tuple(rng.sample(TYPES, rng.randrange(0, 3)))
        cases.append(fixed(tensors, probes, ignored))

with tempfile.TemporaryDirectory(prefix="nl-quant-probe-scales-") as temp:
    temp = Path(temp); cpp = temp / "reference.cpp"; exe = temp / "reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
    lines = [str(len(cases))]
    for tensors, probes, ignored in cases:
        row = [str(len(tensors))]
        for name, typ, candidates in tensors:
            row.extend((name, typ, str(len(candidates))))
            for ct, error in candidates: row.extend((ct, repr(error)))
        row.append(str(len(probes)))
        for name, typ, dkl in probes: row.extend((name, typ, repr(dkl)))
        row.append(str(len(ignored))); row.extend(ignored)
        lines.append(" ".join(row))
    expected = subprocess.run([str(exe)], input="\n".join(lines)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((tensors, probes, ignored), answer) in enumerate(zip(cases, expected)):
        tensor_form = " ".join(
            f"(list :name {json.dumps(name)} :probe-type '{typ} :candidates (list " +
            " ".join(f"(list :type '{ct} :error {error!r})" for ct, error in cs) + "))"
            for name, typ, cs in tensors)
        probe_form = " ".join(f"(list :tensor {json.dumps(name)} :type '{typ} :dkl {dkl!r})"
                              for name, typ, dkl in probes)
        ignored_form = " ".join(f"'{typ}" for typ in ignored)
        call = (f"(nl-llm-quantize-target-probe-scales (list {tensor_form}) "
                f"(list {probe_form}) (list {ignored_form}))")
        if answer == "E":
            forms.append(f"(unless (condition-case nil (progn {call} nil) (error t)) "
                         f"(error \"probe-scale case {ix} should error\"))")
        else:
            fields = answer.split(); ns, nu = int(fields[1]), int(fields[2]); pos = 3
            scales = []
            for _ in range(ns):
                name, value = fields[pos], float(fields[pos+1]); pos += 2
                scales.append(f"(cons {json.dumps(name)} {value!r})")
            unprobed = [json.dumps(x) for x in fields[pos:pos+nu]]
            want = f"(list :scales (list {' '.join(scales)}) :unprobed (list {' '.join(unprobed)}) :scores nil)"
            # Scores are structurally checked separately through their scales and names.
            check = (f"(let ((actual {call})) (unless (and "
                     f"(equal (plist-get actual :scales) (list {' '.join(scales)})) "
                     f"(equal (plist-get actual :unprobed) (list {' '.join(unprobed)})) "
                     f"(= (length (plist-get actual :scores)) {ns})) "
                     f"(error \"probe-scale case {ix}: %S\" actual)))")
            forms.append(check)
    forms.append(f'(princ "TARGET PROBE SCALE PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l", str(script)], check=True)
