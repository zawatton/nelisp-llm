#!/usr/bin/env python3
"""Compare the target candidate auction with b13726 llama-quant.cpp."""
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <queue>
#include <vector>
struct Candidate { uint64_t bytes; float error; };
struct Tensor { float boost; std::vector<Candidate> candidates; int choice = 0; };
struct Upgrade {
    int index; int next; double score;
    bool operator<(const Upgrade & other) const { return score < other.score; }
};
static void relax(const std::vector<Tensor> & tensors, double mu,
                  std::vector<int> & choices, uint64_t & bytes) {
    choices.resize(tensors.size()); bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & tn = tensors[i]; const double eff_mu = mu / tn.boost; int best = 0;
        for (int j = 1; j < (int)tn.candidates.size(); ++j) {
            double lr = (tn.candidates[j].error - tn.candidates[best].error) +
                eff_mu * ((double)tn.candidates[j].bytes - (double)tn.candidates[best].bytes) * 8.0;
            if (lr < -1e-12 || (std::abs(lr) <= 1e-12 &&
                                tn.candidates[j].bytes < tn.candidates[best].bytes)) best = j;
        }
        choices[i] = best; bytes += tn.candidates[best].bytes;
    }
}
static std::vector<int> auction(std::vector<Tensor> & all, uint64_t budget) {
    uint64_t min_bytes = 0, max_bytes = 0;
    for (const auto & tn : all) { min_bytes += tn.candidates.front().bytes; max_bytes += tn.candidates.back().bytes; }
    if (budget <= min_bytes) { for (auto & tn : all) tn.choice = 0; }
    else if (budget >= max_bytes) { for (auto & tn : all) tn.choice = (int)tn.candidates.size()-1; }
    else {
        double mu_lo = 0.0, mu_hi = 1.0; std::vector<int> ch_lo, ch_hi, ch_under, ch_over;
        uint64_t bt_lo, bt_hi = 0, bt_mid = 0; double dummy;
        relax(all, mu_lo, ch_lo, bt_lo);
        int safety = 0;
        do { relax(all, mu_hi, ch_hi, bt_hi); if (bt_hi <= budget) break; mu_hi *= 2.0; }
        while (++safety < 60);
        double gap_under = INFINITY, gap_over = INFINITY;
        for (int i = 0; i < 40; ++i) {
            double mu = 0.5 * (mu_lo + mu_hi); std::vector<int> ch_mid;
            relax(all, mu, ch_mid, bt_mid); double gap = std::abs((double)bt_mid - (double)budget);
            if (bt_mid > budget) { mu_lo = mu; if (gap < gap_over) { gap_over = gap; ch_over = ch_mid; } }
            else { mu_hi = mu; if (gap < gap_under) { gap_under = gap; ch_under = ch_mid; } }
        }
        if (!ch_under.empty()) for (size_t i=0;i<all.size();++i) all[i].choice=ch_under[i];
        else if (!ch_over.empty()) for (size_t i=0;i<all.size();++i) all[i].choice=ch_over[i];
        else if (bt_hi <= budget && !ch_hi.empty()) for (size_t i=0;i<all.size();++i) all[i].choice=ch_hi[i];
        else for (auto & tn : all) tn.choice=0;
        auto current_bytes = [&] { uint64_t cb=0; for (const auto & tn:all) cb+=tn.candidates[tn.choice].bytes; return cb; };
        auto allocate = [&] {
            uint64_t cb=current_bytes(); std::priority_queue<Upgrade> q;
            auto push_next = [&](int i) {
                const auto & tn=all[i]; int next=tn.choice+1;
                if (next<(int)tn.candidates.size()) {
                    double err=std::max(0.0,(double)tn.candidates[tn.choice].error-(double)tn.candidates[next].error);
                    double bytes=(double)tn.candidates[next].bytes-(double)tn.candidates[tn.choice].bytes;
                    if (bytes>1e-12) q.push({i,next,err/bytes*tn.boost});
                }
            };
            for (int i=0;i<(int)all.size();++i) push_next(i);
            while (!q.empty()) {
                auto top=q.top();q.pop(); int i=top.index,next=top.next;
                if (all[i].choice>=next) continue;
                uint64_t delta=all[i].candidates[next].bytes-all[i].candidates[all[i].choice].bytes;
                if (cb+delta<=budget) { cb+=delta;all[i].choice=next;push_next(i); }
            }
        };
        allocate(); std::vector<int> under; for (const auto & tn:all) under.push_back(tn.choice);
        double under_cost=0.0; for (const auto & tn:all) under_cost+=tn.boost*tn.candidates[tn.choice].error;
        const std::vector<int> & over=ch_over.empty()?ch_lo:ch_over;
        for(size_t i=0;i<all.size();++i)all[i].choice=over[i];
        uint64_t cb=current_bytes();
        while(cb>budget) {
            int best=-1; double best_score=INFINITY;
            for(size_t i=0;i<all.size();++i) {
                const auto & tn=all[i]; if(tn.choice==0)continue;
                double err=tn.boost*std::max(0.0,(double)tn.candidates[tn.choice-1].error-(double)tn.candidates[tn.choice].error);
                uint64_t freed=tn.candidates[tn.choice].bytes-tn.candidates[tn.choice-1].bytes;
                double score=err/(double)std::min(freed,cb-budget);
                if(score<best_score){best_score=score;best=(int)i;}
            }
            if(best<0)break;
            cb-=all[best].candidates[all[best].choice].bytes-all[best].candidates[all[best].choice-1].bytes;
            --all[best].choice;
        }
        allocate();
        double cost=0.0;for(const auto & tn:all)cost+=tn.boost*tn.candidates[tn.choice].error;
        if(current_bytes()>budget||cost>=under_cost*(1.0-0.08))
            for(size_t i=0;i<all.size();++i)all[i].choice=under[i];
    }
    std::vector<int> out;for(const auto & tn:all)out.push_back(tn.choice);return out;
}
int main(){
    int count;std::cin>>count;
    while(count--){uint64_t budget;int nt;std::cin>>budget>>nt;std::vector<Tensor> ts(nt);
        for(auto & t:ts){int nc;std::cin>>t.boost>>nc;t.candidates.resize(nc);for(auto & c:t.candidates)std::cin>>c.bytes>>c.error;}
        auto choices=auction(ts,budget);uint64_t bytes=0;double cost=0;
        for(size_t i=0;i<ts.size();++i){auto c=ts[i].candidates[choices[i]];bytes+=c.bytes;cost+=ts[i].boost*c.error;}
        std::cout<<choices.size();for(auto c:choices)std::cout<<" "<<c;
        std::cout<<" "<<bytes<<" "<<std::setprecision(17)<<cost<<"\n";
    }
}
'''

def f32(value): return struct.unpack("<f", struct.pack("<f", value))[0]

cases = [
    (0, []),
    (10, [(1.0, [(10, 1.0), (20, 0.1)])]),
    (14, [(1.0, [(10, 1.0), (20, 0.1)]), (1.0, [(4, 2.0), (8, 0.5)])]),
    # Equal upgrade scores exercise priority_queue tie ordering.
    (30, [(1.0, [(10, 2.0), (20, 1.0)]), (1.0, [(10, 2.0), (20, 1.0)])]),
]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(100):
        tensors = []
        for _ in range(rng.randrange(0, 9)):
            boost = f32(rng.choice((0.5, 1.0, 1.25, 2.5, 6.0, rng.uniform(0.25, 8.0))))
            count = rng.randrange(1, 7)
            size = rng.randrange(1, 1000)
            errors = sorted((f32(rng.uniform(0.001, 20.0)) for _ in range(count)), reverse=True)
            row = [(size, errors[0])]
            for error in errors[1:]:
                size += rng.randrange(1, 500)
                row.append((size, error))
            tensors.append((boost, row))
        minimum = sum(row[0][0] for _, row in tensors)
        maximum = sum(row[-1][0] for _, row in tensors)
        budget = rng.randrange(0, maximum + 1) if maximum else 0
        cases.append((budget, tensors))

with tempfile.TemporaryDirectory(prefix="nl-target-auction-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "auction-reference.cpp", temp / "auction-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for budget, tensors in cases:
        fields = [str(budget), str(len(tensors))]
        for boost, row in tensors:
            fields.extend((repr(boost), str(len(row))))
            for size, error in row: fields.extend((str(size), repr(error)))
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((budget, tensors), answer) in enumerate(zip(cases, expected)):
        fields = answer.split(); n = int(fields[0])
        choices = list(map(int, fields[1:1+n]))
        bytes_expected, cost_expected = fields[1+n], repr(float(fields[2+n]))
        tensor_form = "(list " + " ".join(
            "(list :boost (nl-llm-quantize--round-f32 " + repr(boost) + ") :candidates (list " +
            " ".join("(list :bytes " + str(size) + " :error (nl-llm-quantize--round-f32 " +
                     repr(error) + "))" for size, error in row) + "))"
            for boost, row in tensors) + ")"
        expected_form = (f"(list :choices (list {' '.join(map(str, choices))}) :bytes {bytes_expected} "
                         f":cost {cost_expected})")
        label = repr((budget, tensors))
        forms.append(f"(let ((actual (nl-llm-quantize-target-auction {tensor_form} {budget}))) "
                     f"(unless (equal actual {expected_form}) "
                     f"(error \"auction case {ix}: input={label} actual=%S expected=%S\" actual {expected_form})))")
    forms.append(f'(princ "TARGET AUCTION PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "auction-test.el"
    script.write_text("\n".join(forms)+"\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        subprocess.run(runtime+["-l",str(script)],check=True)
