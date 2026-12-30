#!/usr/bin/env python3
"""Compare composed target budget/pruning/auction planning with b13726 logic."""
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
#include <queue>
#include <vector>
struct Candidate { uint64_t bytes; double error; int type; };
struct Tensor { float boost; std::vector<Candidate> candidates; };
struct Upgrade { int index,next; double score; bool operator<(const Upgrade&o)const{return score<o.score;} };
static void simplify(std::vector<Candidate>&c){std::sort(c.begin(),c.end(),[](auto&a,auto&b){return a.bytes<b.bytes||(a.bytes==b.bytes&&(a.error<b.error||(a.error==b.error&&a.type<b.type)));});c.erase(std::unique(c.begin(),c.end(),[](auto&a,auto&b){return a.bytes==b.bytes;}),c.end());std::vector<Candidate>p;double m=INFINITY;for(auto&x:c)if(x.error<m){m=x.error;p.push_back(x);}c=std::move(p);if(c.size()<3)return;std::vector<Candidate>h;auto cross=[](auto&a,auto&b,auto&z){return ((double)b.bytes-a.bytes)*(z.error-a.error)-((double)z.bytes-a.bytes)*(b.error-a.error);};for(auto&x:c){while(h.size()>=2&&cross(h[h.size()-2],h.back(),x)<=1e-12)h.pop_back();h.push_back(x);}c=std::move(h);}
static std::vector<int> auction(std::vector<Tensor>&ts,uint64_t budget){uint64_t mn=0,mx=0;for(auto&t:ts){mn+=t.candidates.front().bytes;mx+=t.candidates.back().bytes;}std::vector<int>choice(ts.size());if(budget<=mn)return choice;if(budget>=mx){for(size_t i=0;i<ts.size();++i)choice[i]=(int)ts[i].candidates.size()-1;return choice;}auto relax=[&](double mu,std::vector<int>&c,uint64_t&bytes){c.resize(ts.size());bytes=0;for(size_t i=0;i<ts.size();++i){int best=0;for(int j=1;j<(int)ts[i].candidates.size();++j){auto&a=ts[i].candidates[j];auto&b=ts[i].candidates[best];double lr=(a.error-b.error)+(mu/ts[i].boost)*((double)a.bytes-(double)b.bytes)*8.0;if(lr< -1e-12||(std::abs(lr)<=1e-12&&a.bytes<b.bytes))best=j;}c[i]=best;bytes+=ts[i].candidates[best].bytes;}};double lo=0,hi=1;std::vector<int>under,over,hic;uint64_t bt=0;int safe=0;do{relax(hi,hic,bt);if(bt<=budget)break;hi*=2;}while(++safe<60);double gu=INFINITY,go=INFINITY;for(int k=0;k<40;++k){double mu=.5*(lo+hi);std::vector<int>c;relax(mu,c,bt);double gap=std::abs((double)bt-budget);if(bt>budget){lo=mu;if(gap<go){go=gap;over=c;}}else{hi=mu;if(gap<gu){gu=gap;under=c;}}}choice=!under.empty()?under:(!over.empty()?over:((!hic.empty()&&bt<=budget)?hic:std::vector<int>(ts.size())));auto bytes=[&](){uint64_t x=0;for(size_t i=0;i<ts.size();++i)x+=ts[i].candidates[choice[i]].bytes;return x;};auto alloc=[&](){uint64_t cb=bytes();std::priority_queue<Upgrade>q;auto push=[&](int i){int j=choice[i]+1;if(j<(int)ts[i].candidates.size()){auto&a=ts[i].candidates[choice[i]];auto&b=ts[i].candidates[j];double e=std::max(0.0,(double)a.error-b.error),d=(double)(b.bytes-a.bytes);if(d>1e-12)q.push({i,j,e/d*ts[i].boost});}};for(int i=0;i<(int)ts.size();++i)push(i);while(!q.empty()){auto x=q.top();q.pop();if(choice[x.index]>=x.next)continue;uint64_t d=ts[x.index].candidates[x.next].bytes-ts[x.index].candidates[choice[x.index]].bytes;if(cb+d<=budget){cb+=d;choice[x.index]=x.next;push(x.index);}}};alloc();auto underc=choice;double uc=0;for(size_t i=0;i<ts.size();++i)uc+=ts[i].boost*ts[i].candidates[choice[i]].error;auto overc=over.empty()?std::vector<int>(ts.size(),0):over;choice=overc;uint64_t cb=bytes();while(cb>budget){int best=-1;double bs=INFINITY;for(int i=0;i<(int)ts.size();++i){int j=choice[i];if(j==0)continue;auto&a=ts[i].candidates[j];auto&b=ts[i].candidates[j-1];double e=ts[i].boost*std::max(0.0,(double)b.error-(double)a.error);uint64_t freed=a.bytes-b.bytes;double score=e/(double)std::min(freed,cb-budget);if(score<bs){bs=score;best=i;}}if(best<0)break;cb-=ts[best].candidates[choice[best]].bytes-ts[best].candidates[choice[best]-1].bytes;--choice[best];}alloc();double cost=0;for(size_t i=0;i<ts.size();++i)cost+=ts[i].boost*ts[i].candidates[choice[i]].error;if(bytes()>budget||cost>=uc*.92)choice=underc;return choice;}
int main(){int cases;std::cin>>cases;while(cases--){uint64_t request,nq,meta,pinned,pinned_min;int n;std::cin>>request>>nq>>meta>>pinned>>pinned_min>>n;std::vector<Tensor>ts(n);uint64_t minv=0,maxv=0;for(auto&t:ts){int c;std::cin>>t.boost>>c;t.candidates.resize(c);for(auto&x:t.candidates)std::cin>>x.type>>x.bytes>>x.error;simplify(t.candidates);minv+=t.candidates.front().bytes;maxv+=t.candidates.back().bytes;}uint64_t fixed=nq+pinned+meta,minimum=fixed+minv,unpinned=minimum-pinned+pinned_min;bool clamp=request<minimum;if(clamp&&request>=unpinned){std::cout<<"ERR\n";continue;}uint64_t budget=clamp?minv:request-fixed;auto choices=auction(ts,budget);uint64_t variable=0;double cost=0;std::cout<<"OK "<<choices.size();for(size_t i=0;i<ts.size();++i){auto&x=ts[i].candidates[choices[i]];variable+=x.bytes;cost+=ts[i].boost*x.error;}std::cout<<" "<<fixed+variable<<" "<<variable<<" "<<std::setprecision(17)<<cost;for(size_t i=0;i<ts.size();++i)std::cout<<" "<<ts[i].candidates[choices[i]].type;std::cout<<"\n";}}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

cases = []
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        tensor_count = rng.randrange(0, 9)
        tensors = []
        min_variable = 0
        for index in range(tensor_count):
            count = rng.randrange(1, 8)
            size = rng.randrange(32, 600)
            row = []
            for candidate in range(count):
                error = rng.choice((0.0, 1.0, 2.0, 5.0,
                                    rng.uniform(0.01, 25.0)))
                row.append((index * 20 + candidate, size, error))
                size += rng.randrange(1, 250)
            min_variable += row[0][1]
            tensors.append((f32(rng.choice((0.5, 1.0, 1.25, 2.5, 6.0,
                                             rng.uniform(0.25, 8.0)))), row))
        nonquant = rng.randrange(0, 2000)
        metadata = rng.randrange(0, 1000)
        pinned = rng.randrange(0, 3000)
        pinned_min = rng.randrange(0, pinned + 1)
        minimum = nonquant + metadata + pinned + min_variable
        unpinned_minimum = minimum - pinned + pinned_min
        maximum = nonquant + metadata + pinned + sum(row[-1][1] for _, row in tensors)
        request = rng.choice((0, max(0, unpinned_minimum - 1), unpinned_minimum,
                              max(0, minimum - 1), minimum, maximum,
                              maximum + rng.randrange(0, 4000),
                              rng.randrange(0, maximum + 1)))
        cases.append((request, rng.randrange(1, 100000), nonquant, metadata,
                      pinned, pinned_min, tensors))

with tempfile.TemporaryDirectory(prefix="nl-quant-target-plan-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "plan-reference.cpp", temp / "plan-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for request, elements, nonquant, metadata, pinned, pinned_min, tensors in cases:
        fields = [str(request), str(nonquant), str(metadata), str(pinned), str(pinned_min), str(len(tensors))]
        for boost, row in tensors:
            fields.extend((repr(boost), str(len(row))))
            for kind, size, error in row:
                fields.extend((str(kind), str(size), repr(error)))
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, (case, answer) in enumerate(zip(cases, expected)):
        request, elements, nonquant, metadata, pinned, pinned_min, tensors = case
        tensor_form = "(list " + " ".join(
            f"(list :boost (nl-llm-quantize--round-f32 {boost!r}) :candidates (list " +
            " ".join(f"(list :type {kind} :bytes {size} :error "
                     f"{error!r})"
                     for kind, size, error in row) + "))"
            for boost, row in tensors) + ")"
        options = f"(list :target-size {request})"
        if answer == "ERR":
            expected_form = "'error"
        else:
            fields = answer.split(); count = int(fields[1])
            total_bytes, variable_bytes, cost = int(fields[2]), int(fields[3]), float(fields[4])
            type_ids = list(map(int, fields[5:5+count]))
            selected_types = "'(" + " ".join(map(str, type_ids)) + ")"
            expected_form = (f"(list {total_bytes} {variable_bytes} {cost!r} {selected_types})")
        forms.append(f"(let ((actual (condition-case nil "
                     f"(nl-llm-quantize-plan-target-candidates {options} {elements} "
                     f"{nonquant} {metadata} {tensor_form} {pinned} {pinned_min}) "
                     f"(error 'error)))) "
                     f"(let ((got (if (eq actual 'error) 'error "
                     f"(list (plist-get actual :total-bytes) "
                     f"(plist-get actual :variable-bytes) (plist-get actual :cost) "
                     f"(mapcar (lambda (candidate) (plist-get candidate :type)) "
                     f"(plist-get actual :candidates)))))) "
                     f"(unless (equal got {expected_form}) "
                     f"(error \"target plan case {ix}: %S expected=%S\" got {expected_form}))))")
    forms.append("(let ((resolved (nl-llm-quantize-target-apply-selections "
                 "'((:name \"a\" :type f32) (:name \"b\" :type q8_0)) "
                 "'((:name \"b\" :type 2))))) "
                 "(unless (and (eq (plist-get (car resolved) :type) 'f32) "
                 "(eq (plist-get (cadr resolved) :type) 'q4_0)) "
                 "(error \"target plan selection mapping\")))")
    forms.append("(unless (and (condition-case nil "
                 "(progn (nl-llm-quantize-target-apply-selections "
                 "'((:name \"a\" :type f32)) '((:name \"missing\" :type q4_0))) nil) "
                 "(error t)) (condition-case nil "
                 "(progn (nl-llm-quantize-target-apply-selections "
                 "'((:name \"a\" :type f32)) "
                 "'((:name \"a\" :type q4_0) (:name \"a\" :type q5_0))) nil) "
                 "(error t))) (error \"target plan selection validation\"))")
    forms.append("(let* ((plan (nl-llm-quantize-plan-target-candidates "
                 "'(:target-size 36) 64 0 0 "
                 "'((:name \"tensor.target\" :boost 1.0 "
                 ":candidates ((:type 2 :bytes 36 :error 0.0)))) 0 0)) "
                 "(selected (car (plist-get plan :candidates)))) "
                 "(unless (and (equal (plist-get selected :name) \"tensor.target\") "
                 "(= (plist-get selected :type) 2)) "
                 "(error \"target plan lost tensor identity\")))")
    forms.append(f'(princ "TARGET PLAN PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "plan-test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
