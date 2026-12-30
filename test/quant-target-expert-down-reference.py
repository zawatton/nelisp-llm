#!/usr/bin/env python3
"""Compare expert FFN-down cap and its re-auction with b13726 source logic."""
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
#include <limits>
#include <queue>
#include <regex>
#include <string>
#include <vector>
struct Candidate { uint64_t bytes; float bpw; double error; int type; };
struct Tensor { std::string name; uint64_t ne; float boost; int choice; std::vector<Candidate> candidates; };
struct Upgrade { int index,next; double score; bool operator<(const Upgrade &o)const{return score<o.score;} };
static std::vector<int> auction(std::vector<Tensor> &ts, uint64_t budget) {
  uint64_t mn=0,mx=0;for(auto&t:ts){mn+=t.candidates.front().bytes;mx+=t.candidates.back().bytes;}
  std::vector<int> out(ts.size(),0);if(budget<=mn)return out;
  if(budget>=mx){for(size_t i=0;i<ts.size();++i)out[i]=(int)ts[i].candidates.size()-1;return out;}
  auto relax=[&](double mu,std::vector<int>&c,uint64_t&bytes){c.resize(ts.size());bytes=0;for(size_t i=0;i<ts.size();++i){int best=0;for(int j=1;j<(int)ts[i].candidates.size();++j){const auto&a=ts[i].candidates[j];const auto&b=ts[i].candidates[best];double lr=(a.error-b.error)+(mu/ts[i].boost)*((double)a.bytes-(double)b.bytes)*8.0;if(lr< -1e-12||(std::abs(lr)<=1e-12&&a.bytes<b.bytes))best=j;}c[i]=best;bytes+=ts[i].candidates[best].bytes;}};
  double lo=0,hi=1;std::vector<int> under,over,hi_c;uint64_t b=0;int safety=0;do{relax(hi,hi_c,b);if(b<=budget)break;hi*=2;}while(++safety<60);
  double gu=INFINITY,go=INFINITY;for(int k=0;k<40;++k){double mu=.5*(lo+hi);std::vector<int> c;relax(mu,c,b);double gap=std::abs((double)b-(double)budget);if(b>budget){lo=mu;if(gap<go){go=gap;over=c;}}else{hi=mu;if(gap<gu){gu=gap;under=c;}}}
  out=!under.empty()?under:(!over.empty()?over:((!hi_c.empty()&&b<=budget)?hi_c:std::vector<int>(ts.size(),0)));
  auto bytes=[&](){uint64_t v=0;for(size_t i=0;i<ts.size();++i)v+=ts[i].candidates[out[i]].bytes;return v;};
  auto allocate=[&](){uint64_t cb=bytes();std::priority_queue<Upgrade> q;auto push=[&](int i){int j=out[i]+1;if(j<(int)ts[i].candidates.size()){auto&a=ts[i].candidates[out[i]];auto&z=ts[i].candidates[j];double e=std::max(0.0,(double)a.error-(double)z.error),d=(double)(z.bytes-a.bytes);if(d>1e-12)q.push({i,j,e/d*ts[i].boost});}};for(int i=0;i<(int)ts.size();++i)push(i);while(!q.empty()){auto x=q.top();q.pop();if(out[x.index]>=x.next)continue;uint64_t d=ts[x.index].candidates[x.next].bytes-ts[x.index].candidates[out[x.index]].bytes;if(cb+d<=budget){cb+=d;out[x.index]=x.next;push(x.index);}}};
  allocate();std::vector<int> under_c=out;double uc=0;for(size_t i=0;i<ts.size();++i)uc+=ts[i].boost*ts[i].candidates[out[i]].error;
  std::vector<int> over_c=over.empty()?std::vector<int>(ts.size(),0):over;for(size_t i=0;i<ts.size();++i)out[i]=over_c[i];uint64_t cb=bytes();
  while(cb>budget){int best=-1;double bs=INFINITY;for(int i=0;i<(int)ts.size();++i){int j=out[i];if(j==0)continue;auto&a=ts[i].candidates[j];auto&z=ts[i].candidates[j-1];double e=ts[i].boost*std::max(0.0,(double)z.error-(double)a.error);uint64_t freed=a.bytes-z.bytes;double score=e/(double)std::min(freed,cb-budget);if(score<bs){bs=score;best=i;}}if(best<0)break;cb-=ts[best].candidates[out[best]].bytes-ts[best].candidates[out[best]-1].bytes;--out[best];}
  allocate();double cost=0;for(size_t i=0;i<ts.size();++i)cost+=ts[i].boost*ts[i].candidates[out[i]].error;if(bytes()>budget||cost>=uc*.92)out=under_c;return out;
}
static std::vector<int> cap(std::vector<Tensor> all,uint64_t budget){
  std::vector<int> role,siblings;auto match=[](const std::string&n,const std::string&tail){std::regex r("blk\\.[0-9]+\\."+tail+"\\.weight");return std::regex_match(n,r);};
  for(size_t i=0;i<all.size();++i){if(match(all[i].name,"ffn_down_exps"))role.push_back((int)i);if(match(all[i].name,"ffn_gate_exps")||match(all[i].name,"ffn_up_exps"))siblings.push_back((int)i);}
  auto mean=[&](const std::string&tail){double num=0,den=0;for(auto&t:all)if(match(t.name,tail)){num+=(double)t.ne*(double)t.candidates[t.choice].bpw;den+=(double)t.ne;}return den>0?num/den:-1.0;};
  double down=mean("ffn_down_exps"),gate=mean("ffn_gate_exps"),up=mean("ffn_up_exps"),sib=std::max(gate,up);std::vector<int> out;for(int i:role)if(all[i].candidates[all[i].choice].bpw>sib)out.push_back(i);
  if(role.empty()||sib<=0||down<=sib||out.empty()){std::vector<int>r;for(auto&t:all)r.push_back(t.choice);return r;}
  uint64_t locked=0;std::vector<int> final(all.size(),-1);std::vector<Tensor> remaining;std::vector<int> ids;std::vector<std::vector<int>> maps;
  for(size_t i=0;i<all.size();++i){auto t=all[i];int ch=t.choice;if(std::find(out.begin(),out.end(),(int)i)!=out.end()){int best=-1;double bp=-1;for(int j=0;j<(int)t.candidates.size();++j)if(t.candidates[j].bpw<=sib&&t.candidates[j].bpw>bp){best=j;bp=t.candidates[j].bpw;}if(best<0){remaining.push_back(t);ids.push_back(i);std::vector<int>m;for(int j=0;j<(int)t.candidates.size();++j)m.push_back(j);maps.push_back(m);continue;}final[i]=best;locked+=t.candidates[best].bytes;continue;}
    if(std::find(siblings.begin(),siblings.end(),(int)i)!=siblings.end()){final[i]=ch;locked+=t.candidates[ch].bytes;continue;}
    std::vector<int>mapping; if(std::find(role.begin(),role.end(),(int)i)!=role.end()){std::vector<Candidate>keep;for(int j=0;j<(int)t.candidates.size();++j)if(t.candidates[j].bpw<=sib){keep.push_back(t.candidates[j]);mapping.push_back(j);}int nc=-1;for(int j=0;j<(int)keep.size();++j)if(keep[j].type==t.candidates[ch].type){nc=j;break;}if(nc>=0){t.candidates=keep;t.choice=nc;}else{mapping.clear();for(int j=0;j<(int)t.candidates.size();++j)mapping.push_back(j);}}
    else for(int j=0;j<(int)t.candidates.size();++j)mapping.push_back(j);
    remaining.push_back(t);ids.push_back(i);maps.push_back(mapping);
  }
  auto selected=auction(remaining,budget>locked?budget-locked:0);for(size_t j=0;j<ids.size();++j)final[ids[j]]=maps[j][selected[j]];return final;
}
int main(){int count;std::cin>>count;while(count--){uint64_t budget;int n;std::cin>>budget>>n;std::vector<Tensor>ts(n);for(auto&t:ts){int c;std::cin>>t.name>>t.ne>>t.boost>>t.choice>>c;t.candidates.resize(c);for(auto&x:t.candidates)std::cin>>x.type>>x.bytes>>x.bpw>>x.error;}auto r=cap(ts,budget);std::cout<<r.size();for(int x:r)std::cout<<" "<<x;std::cout<<"\n";}}
'''

def name_for(rng, i):
    return rng.choice((f"blk.{i}.ffn_down_exps.weight", f"blk.{i}.ffn_gate_exps.weight",
                       f"blk.{i}.ffn_up_exps.weight", f"blk.{i}.attn_q.weight",
                       f"blk.{i}.ffn_down_exps.weight.extra"))

cases = []
fixed_tensors = []
for i in range(8):
    fixed_tensors.append((f"blk.{i}.ffn_down_exps.weight", 700+i*9, 1.0,
                          2 if i < 7 else 1,
                          [(1, 100+i, 1.0, 10.0), (2, 220+i, 2.0, 5.0),
                           (3, 370+i, 4.0, 1.0)]))
    fixed_tensors.append((f"blk.{i}.ffn_gate_exps.weight", 900+i*7, 1.0, 1,
                          [(1, 130+i, 1.0, 10.0), (2, 250+i, 2.0, 5.0),
                           (3, 410+i, 4.0, 1.0)]))
    fixed_tensors.append((f"blk.{i}.ffn_up_exps.weight", 850+i*8, 1.0, 1,
                          [(1, 125+i, 1.0, 10.0), (2, 245+i, 2.0, 5.0),
                           (3, 405+i, 4.0, 1.0)]))
fixed_tensors.append(("blk.9.attn_q.weight", 4000, 1.0, 0,
                      [(1, 300, 1.0, 10.0), (2, 500, 2.0, 5.0),
                       (3, 800, 4.0, 1.0)]))
cases.extend((budget, fixed_tensors) for budget in (3000, 5000, 7000, 10000))
for seed in (13, 37, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        layer_count = rng.randrange(0, 17)
        tensors = []
        for i in range(layer_count):
            row = []
            size = rng.randrange(64, 512)
            count = rng.randrange(1, 5)
            base = rng.uniform(1.0, 4.0)
            for j in range(count):
                row.append((i * 10 + j, size,
                            base + j * rng.uniform(0.2, 1.0),
                            max(0.01, 10.0 - j * rng.uniform(1.0, 3.0))))
                size += rng.randrange(32, 120)
            choice = rng.randrange(count)
            tensors.append((name_for(rng, i), rng.randrange(100, 5000),
                            rng.choice((0.5, 1.0, 1.25, 2.5, 6.0)), choice, row))
        budget = rng.randrange(0, sum(t[4][-1][1] for t in tensors) + 1) if tensors else 0
        cases.append((budget, tensors))

with tempfile.TemporaryDirectory(prefix="nl-quant-expert-down-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "expert-reference.cpp", temp / "expert-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for budget, tensors in cases:
        fields = [str(budget), str(len(tensors))]
        for name, elements, boost, choice, row in tensors:
            fields.extend((name, str(elements), repr(boost), str(choice), str(len(row))))
            for kind, size, bpw, error in row:
                fields.extend((str(kind), str(size), repr(bpw), repr(error)))
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((budget, tensors), answer) in enumerate(zip(cases, expected)):
        fields = list(map(int, answer.split())); choices = fields[1:]
        tensor_forms = []
        for name, elements, boost, choice, row in tensors:
            candidates = " ".join(
                f"(list :type {kind} :bytes {size} :bpw {bpw!r} :error {error!r})"
                for kind, size, bpw, error in row)
            tensor_forms.append(
                f"(list :name {json.dumps(name)} :n-elements {elements} :boost {boost!r} "
                f":choice {choice} :candidates (list {candidates}))")
        expected_form = "'(" + " ".join(map(str, choices)) + ")"
        forms.append(f"(let ((actual (nl-llm-quantize-target-expert-down-cap "
                     f"(list {' '.join(tensor_forms)}) {budget}))) "
                     f"(unless (equal (plist-get actual :choices) {expected_form}) "
                     f"(error \"expert-down case {ix}: %S expected=%S\" actual {expected_form})))")
    forms.append(f'(princ "TARGET EXPERT DOWN PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "expert-test.el"; script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
