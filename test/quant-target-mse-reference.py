#!/usr/bin/env python3
"""Compare the unweighted target MSE path with b13726 source arithmetic."""
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>
struct Row { std::vector<float> x,y; };
struct Slice { int64_t nrows; bool has_values,has_acts; std::vector<float> values,acts; std::vector<Row> rows; };
int main(){int count;std::cin>>count;while(count--){int ns;std::cin>>ns;std::vector<Slice>s(ns);for(auto&a:s){int nr;std::cin>>a.nrows>>nr>>a.has_values>>a.has_acts;a.rows.resize(nr);for(auto&r:a.rows){int n;std::cin>>n;r.x.resize(n);r.y.resize(n);for(int i=0;i<n;++i)std::cin>>r.x[i];for(int i=0;i<n;++i)std::cin>>r.y[i];}if(a.has_values){int n;std::cin>>n;a.values.resize(n);for(float&v:a.values)std::cin>>v;}if(a.has_acts){int n;std::cin>>n;a.acts.resize(n);for(float&v:a.acts)std::cin>>v;}}double total=0.0,wcetotal=0.0;for(auto&a:s){std::vector<double> mse;double wceslice=0.0;for(auto&r:a.rows){double norm=0.0,err=0.0,bias=0.0,bias_err=0.0;for(size_t i=0;i<r.x.size();++i){float x=r.x[i];double d=(double)r.y[i]-(double)x;if(a.has_values&&a.has_acts){double act=(double)a.acts[i];double variance=std::max(0.0,(double)a.values[i]-act*act);norm+=variance*(double)x*(double)x;bias+=act*(double)x;double w=(double)std::max(0.0f,a.values[i]);err+=w*d*d;bias_err+=act*d;}else if(a.has_values){float w=std::max(0.0f,a.values[i]);float wx=w*x;norm+=(double)(wx*x);err+=(double)w*d*d;}else{norm+=(double)(x*x);err+=d*d;}}if(a.has_values&&a.has_acts){norm+=bias*bias;err+=bias_err*bias_err;}mse.push_back(norm>1e-12?err/norm:0.0);if(a.has_values){double dot=0.0,nx=0.0,ny=0.0;for(size_t i=0;i<r.x.size();++i){double w=std::max(0.0f,a.values[i]);double x=r.x[i],y=r.y[i],yw=y*w;dot+=x*yw;ny+=y*yw;nx+=x*x*w;}double p=nx*ny,cs=p<=1e-12?(nx<=1e-12&&ny<=1e-12?1.0:0.0):dot/std::sqrt(p);cs=std::min(1.0,std::max(-1.0,cs));wceslice+=(1.0-cs);}}if(!mse.empty()){double mean;if(mse.size()<100){mean=std::accumulate(mse.begin(),mse.end(),0.0)/(double)mse.size();}else{size_t k=(size_t)((double)mse.size()*0.01);std::nth_element(mse.begin(),mse.begin()+k,mse.end());std::nth_element(mse.begin()+k,mse.end()-k,mse.end());double sum=std::accumulate(mse.begin()+k,mse.end()-k,0.0);mean=sum/std::max(1.0,(double)(mse.size()-2*k));}total+=mean*(double)a.nrows;wcetotal+=wceslice/(double)a.rows.size()*(double)a.nrows;}}std::cout<<std::setprecision(17)<<total<<" "<<wcetotal<<"\n";}}
'''

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

cases = [
    [],
    [(1, [], None, None)],
    [(7, [([0.0], [0.0]), ([1.0], [1.0])], None, None)],
    [(3, [([0.0], [1.0]), ([2.0], [1.0])], [1.0], None)],
    [(4, [([1.0], [1.25]), ([0.0], [0.0]), ([-2.0], [-1.0])], [-1.0], [0.5])],
]
for row_count in (99, 100, 199, 200):
    trim_rows = [([1.0], [1.0])] * (row_count - 2)
    trim_rows += [([1.0], [2.0]), ([1.0], [4.0])]
    cases.append([(1, trim_rows, None, None)])
for seed in (11, 29, 7851, 657520, 987654321, 0, 1, 2, 3, 4,
             5, 7, 17, 33, 64, 100, 4099, 2581, 918273, 314159,
             271828, 1234567, 8675309, 424242, 20250308):
    rng = random.Random(seed)
    for _ in range(40):
        slices = []
        for _ in range(rng.randrange(0, 4)):
            width = rng.choice((1, 2, 3, 8, 16, 32, rng.randrange(1, 33)))
            rows = []
            for _ in range(rng.randrange(0, 11)):
                cols = width
                shape = rng.randrange(7)
                if shape == 0:
                    source = [0.0] * cols
                elif shape == 1:
                    source = [rng.choice((-2.0, -1.0, 0.0, 1.0, 2.0)) for _ in range(cols)]
                elif shape == 2:
                    source = [float(i) / max(1, cols-1) for i in range(cols)]
                else:
                    source = [rng.gauss(0.0, rng.choice((0.001, 0.1, 1.0, 20.0)))
                              for _ in range(cols)]
                source = [f32(x) for x in source]
                decoded = [f32(x if shape == 0 or rng.randrange(4) == 0
                               else x + rng.gauss(0.0, 0.05)) for x in source]
                rows.append((source, decoded))
            values = None
            if rows and rng.randrange(2):
                pattern = rng.randrange(4)
                width = len(rows[0][0])
                values = ([0.0] * width if pattern == 0 else
                          [-rng.random() for _ in range(width)] if pattern == 1 else
                          [f32(rng.uniform(0.0, 8.0)) for _ in range(width)])
            activations = ([f32(rng.uniform(-1.5, 1.5)) for _ in range(width)]
                           if rows and rng.randrange(2) else None)
            slices.append((rng.randrange(max(1, len(rows)), 40), rows,
                           values, activations))
        cases.append(slices)

trim_rng = random.Random(8675309)
for row_count in (100, 101, 128, 199, 200, 201, 256, 300):
    width = trim_rng.choice((1, 2, 3, 8, 16, 32))
    rows = []
    for _ in range(row_count):
        source = [f32(trim_rng.gauss(0.0, trim_rng.choice((0.001, 0.1, 1.0, 20.0))))
                  for _ in range(width)]
        decoded = [f32(value + trim_rng.gauss(0.0, 0.05)) for value in source]
        rows.append((source, decoded))
    values = [f32(trim_rng.uniform(0.0, 8.0)) for _ in range(width)]
    activations = ([f32(trim_rng.uniform(-1.5, 1.5)) for _ in range(width)]
                   if row_count % 2 else None)
    cases.append([(trim_rng.randrange(1, 40), rows, values, activations)])

with tempfile.TemporaryDirectory(prefix="nl-quant-target-mse-") as temp:
    temp = Path(temp); cpp = temp / "mse-reference.cpp"; exe = temp / "mse-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for slices in cases:
        fields = [str(len(slices))]
        for nrows, rows, values, activations in slices:
            fields.extend((str(nrows), str(len(rows)), str(int(values is not None)),
                           str(int(activations is not None))))
            for source, decoded in rows:
                fields.append(str(len(source)))
                fields.extend(repr(x) for x in source)
                fields.extend(repr(x) for x in decoded)
            if values is not None:
                fields.append(str(len(values)))
                fields.extend(repr(x) for x in values)
            if activations is not None:
                fields.append(str(len(activations)))
                fields.extend(repr(x) for x in activations)
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records)+"\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    case_forms = []
    wce_forms = []
    for ix, (slices, value) in enumerate(zip(cases, expected)):
        expected_mse, expected_wce = map(float, value.split())
        slice_forms = []
        wce_slice_forms = []
        for nrows, rows, values, activations in slices:
            row_forms = []
            for source, decoded in rows:
                xs = " ".join(f"(nl-llm-quantize--round-f32 {x!r})" for x in source)
                ys = " ".join(f"(nl-llm-quantize--round-f32 {y!r})" for y in decoded)
                row_forms.append(f"(list :source (vector {xs}) :dequantized (vector {ys}))")
            value_form = ("nil" if values is None else "(vector " + " ".join(
                f"(nl-llm-quantize--round-f32 {value!r})" for value in values) + ")")
            activation_form = ("nil" if activations is None else "(vector " + " ".join(
                f"(nl-llm-quantize--round-f32 {value!r})" for value in activations) + ")")
            slice_forms.append(f"(list :n-rows {nrows} :values {value_form} :activations {activation_form} :rows (list {' '.join(row_forms)}))")
            if values is not None:
                wce_slice_forms.append(f"(list :n-rows {nrows} :values {value_form} :rows (list {' '.join(row_forms)}))")
        want = expected_mse
        case_forms.append(
            f"(let ((actual (nl-llm-quantize-target-score-mse-rows (list {' '.join(slice_forms)})))) "
            f"(unless (and (= (plist-get actual :error) {want!r}) "
            f"(= (plist-get actual :mse) {want!r})) "
            f"(error \"target MSE case {ix}: %S expected={want!r}\" actual)))")
        if wce_slice_forms:
            wce_forms.append(
                f"(let ((actual (nl-llm-quantize-target-score-wce-rows (list {' '.join(wce_slice_forms)})))) "
                f"(unless (and (= (plist-get actual :error) {expected_wce!r}) "
                f"(= (plist-get actual :wce) {expected_wce!r})) "
                f"(error \"target WCE case {ix}: %S expected={expected_wce!r}\" actual)))")
    case_forms.extend(wce_forms)
    chunk_size = 20
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent/"nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT/"lisp"), "-L", str(ROOT/"tools"), "-l", str(ROOT/"tools/quantize.el")],
    ):
        for offset in range(0, len(case_forms), chunk_size):
            chunk = case_forms[offset:offset+chunk_size]
            forms = [";;; -*- lexical-binding: t; -*-",
                     "(require 'nl-llm-quantize-options)"] + chunk
            forms.append(f'(princ "TARGET MSE PASS chunk={offset//chunk_size+1} cases={len(chunk)}\\n")')
            script = temp / f"mse-test-{offset//chunk_size}.el"
            script.write_text("\n".join(forms)+"\n")
            subprocess.run(runtime+["-l", str(script)], check=True)
