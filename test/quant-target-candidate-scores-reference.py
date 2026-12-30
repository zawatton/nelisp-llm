#!/usr/bin/env python3
"""Compare target candidate scoring with b13726 quantize/dequantize rows."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
SOURCE = r'''#include "ggml.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
static void decode(enum ggml_type t,const uint8_t*q,float*y,int n){
 if(t==GGML_TYPE_F16){ggml_fp16_to_fp32_row((const ggml_fp16_t*)q,y,n);return;}
 if(t==GGML_TYPE_BF16){ggml_bf16_to_fp32_row((const ggml_bf16_t*)q,y,n);return;}
 const auto*tr=ggml_get_type_traits(t);tr->to_float(q,y,n);
}
int main(int argc,char**argv){std::ifstream f(argv[1],std::ios::binary);std::vector<float>raw;float z;while(f.read((char*)&z,4))raw.push_back(z);size_t cur=0;int nc;std::cin>>nc;for(int c=0;c<nc;++c){std::string name;int ns,nt;std::cin>>name>>ns>>nt;std::vector<ggml_type>types(nt);for(auto&t:types){int id;std::cin>>id;t=(ggml_type)id;}struct S{int nrows,nr,w,hv,ha,hw;std::vector<std::vector<float>>rows;std::vector<float>v,a,im,cv;};std::vector<S>s(ns);for(auto&x:s){std::cin>>x.nrows>>x.nr>>x.w>>x.hv>>x.ha>>x.hw;x.rows.resize(x.nr);for(auto&r:x.rows){r.assign(raw.begin()+cur,raw.begin()+cur+x.w);cur+=x.w;}if(x.hv){x.v.assign(raw.begin()+cur,raw.begin()+cur+x.w);cur+=x.w;}if(x.ha){x.a.assign(raw.begin()+cur,raw.begin()+cur+x.w);cur+=x.w;}if(x.hw){x.im.assign(raw.begin()+cur,raw.begin()+cur+x.w);cur+=x.w;}}
 bool angle=name.find("attn_q.weight")!=std::string::npos||name.find("attn_k.weight")!=std::string::npos||name.find("attn_qkv.weight")!=std::string::npos||name.find("attn_q_a.weight")!=std::string::npos||name.find("attn_q_b.weight")!=std::string::npos;bool wce=angle;for(auto&x:s)wce=wce&&x.hv&&x.ha;for(auto&x:s)if(x.hv){x.cv=x.v;std::vector<float>logs;for(float v:x.v)if(v>0.0f)logs.push_back(std::log(v));if(logs.size()>=8&&logs.size()>=(size_t)x.w/2){auto mid=logs.begin()+logs.size()/2;std::nth_element(logs.begin(),mid,logs.end());float med=*mid;for(float&v:logs)v=std::fabs(v-med);std::nth_element(logs.begin(),mid,logs.end());float mad=*mid;if(mad>1e-6f*std::max(1.0f,std::fabs(med))){float cap=std::exp(med+4.0f*1.4826f*mad);for(float&v:x.cv)v=std::min(v,cap);}}}
 std::cout<<nt<<' ';for(auto t:types){double total=0;int64_t bytes=0;int width=s.empty()?0:s[0].w;auto block=ggml_blck_size(t);auto tbytes=ggml_type_size(t);bool valid=true;for(auto&x:s)if(x.w%block)valid=false;if(!valid){std::cout<<"invalid ";continue;}for(auto&x:s){bytes+=(int64_t)x.nrows*(x.w/block)*tbytes;std::vector<double>mse;double cos_sum=0;for(auto&row:x.rows){std::vector<uint8_t>q(tbytes*(width/block)+256);std::vector<float>y(width);const float*im=x.hv?(wce?x.v.data():x.cv.data()):(x.hw?x.im.data():nullptr);ggml_quantize_chunk(t,row.data(),q.data(),0,1,width,im);decode(t,q.data(),y.data(),width);if(wce){double dot=0,nx=0,ny=0;for(int i=0;i<width;++i){double w=std::max(0.0f,x.cv[i]);double xx=row[i],yy=y[i],yw=yy*w;dot+=xx*yw;ny+=yy*yw;nx+=xx*xx*w;}double p=nx*ny,cs=p<=1e-12?(nx<=1e-12&&ny<=1e-12?1.0:0.0):dot/std::sqrt(p);cs=std::clamp(cs,-1.0,1.0);cos_sum+=1-cs;}else{double norm=0,err=0,bias=0,biaserr=0;for(int i=0;i<width;++i){double xx=row[i],d=(double)y[i]-xx;if(x.hv&&x.ha){double a=x.a[i],var=std::max(0.0,(double)x.cv[i]-a*a),w=std::max(0.0f,x.cv[i]);norm+=var*xx*xx;bias+=a*xx;err+=w*d*d;biaserr+=a*d;}else if(x.hv){float w=std::max(0.0f,x.cv[i]),wx=w*row[i];norm+=(double)(wx*row[i]);err+=(double)w*d*d;}else{norm+=(double)(row[i]*row[i]);err+=d*d;}}if(x.hv&&x.ha){norm+=bias*bias;err+=biaserr*biaserr;}mse.push_back(norm>1e-12?err/norm:0.0);}}
 if(wce)total+=cos_sum/(double)x.nr*x.nrows;else if(!mse.empty())total+=std::accumulate(mse.begin(),mse.end(),0.0)/(double)mse.size()*x.nrows;}
 float bpw=(float)tbytes*8.0f/(float)ggml_blck_size(t);bool ip=name.find("attn_q")!=std::string::npos||name.find("attn_k")!=std::string::npos||name.find("attn_o")!=std::string::npos||name.find("attn_v")!=std::string::npos;if(ip)total*=1.0f+0.5f*std::pow(2.0f,3.0f-bpw);std::cout<<(int)t<<':'<<bytes<<':'<<std::setprecision(9)<<bpw<<':'<<std::setprecision(17)<<total<<' ';}std::cout<<'\n';}}
'''

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

def main():
    cases = []
    values = []
    ids = {"f16": 1, "q4_0": 2, "q4_1": 3, "q8_0": 8,
           "q2_K": 10, "q4_K": 12}
    seeds = (11, 29, 7851, 657520, 987654321, 0, 1, 2, 3, 4,
             5, 7, 17, 33, 64, 100, 4099, 2581, 918273, 314159,
             271828, 1234567, 8675309, 424242, 20250308)
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(10):
            width = rng.choice((32, 64, 256))
            types = ["f16", "q4_0", "q4_1", "q8_0"]
            if width == 256:
                types += ["q2_K", "q4_K"]
            name = rng.choice(("blk.0.attn_q.weight", "blk.2.attn_k.weight",
                               "blk.1.ffn_up.weight", "output.weight"))
            slices = []
            for _slice in range(rng.randrange(1, 4)):
                row_count = rng.randrange(1, 7)
                nrows = row_count + rng.randrange(0, 50)
                shape = rng.randrange(5)
                rows = []
                for _row in range(row_count):
                    if shape == 0:
                        row = [0.0] * width
                    elif shape == 1:
                        row = [rng.choice((-2.0, -1.0, 0.0, 1.0, 2.0)) for _ in range(width)]
                    elif shape == 2:
                        row = [(i / max(1, width - 1) - 0.5) * 8 for i in range(width)]
                    else:
                        row = [rng.gauss(0, rng.choice((0.01, 0.2, 1.0, 20.0)))
                               for _ in range(width)]
                    row = [f32(x) for x in row]
                    rows.append(row)
                    values.extend(row)
                has_values = rng.randrange(2)
                has_acts = rng.randrange(2)
                has_imatrix = rng.randrange(2)
                vec = lambda: [f32(rng.uniform(0.0, 8.0)) for _ in range(width)]
                vals = vec() if has_values else None
                acts = [f32(rng.uniform(-1.5, 1.5)) for _ in range(width)] if has_acts else None
                im = vec() if has_imatrix else None
                for vector in (vals, acts, im):
                    if vector is not None:
                        values.extend(vector)
                slices.append({"nrows": nrows, "rows": rows, "values": vals,
                               "acts": acts, "imatrix": im})
            cases.append((name, types, slices))

    raw = struct.pack("<" + "f" * len(values), *values)
    with tempfile.TemporaryDirectory(prefix="nl-target-candidates-") as td:
        td = Path(td)
        raw_path = td / "shared-f32le.bin"
        raw_path.write_bytes(raw)
        cpp = td / "candidate.cpp"
        exe = td / "candidate"
        cpp.write_text(SOURCE)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I",
                        str(LLAMA / "src/ggml/include"), str(cpp), "-L", str(LIB),
                        "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(exe)], check=True)
        metadata = [str(len(cases))]
        cursor = 0
        forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
                 f"(defconst candidate-raw (with-temp-buffer (set-buffer-multibyte nil) (insert-file-contents-literally {json.dumps(str(raw_path))}) (buffer-string)))",
                 "(defun candidate-vec (offset count) (nl-llm-ggml-decode 'f32 (substring candidate-raw (* 4 offset) (* 4 (+ offset count))) count))"]
        for ci, (name, types, slices) in enumerate(cases):
            metadata.extend((name, str(len(slices)), str(len(types))))
            metadata.extend(str(ids[t]) for t in types)
            slice_forms = []
            for sl in slices:
                rows = sl["rows"]
                metadata.extend((str(sl["nrows"]), str(len(rows)), str(len(rows[0])),
                                 str(int(sl["values"] is not None)),
                                 str(int(sl["acts"] is not None)),
                                 str(int(sl["imatrix"] is not None))))
                row_forms = []
                for row in rows:
                    row_forms.append(f"(candidate-vec {cursor} {len(row)})")
                    cursor += len(row)
                sub = f"(list :n-rows {sl['nrows']} :rows (list {' '.join(row_forms)})"
                for key, val in (("values", sl["values"]), ("activations", sl["acts"]),
                                 ("imatrix", sl["imatrix"])):
                    if val is not None:
                        sub += f" :{key} (candidate-vec {cursor} {len(val)})"
                        cursor += len(val)
                sub += ")"
                slice_forms.append(sub)
            forms.append(f"(let ((got (nl-llm-quantize-target-score-candidates {json.dumps(name)} (list {' '.join(slice_forms)}) '({' '.join(types)})))) (let ((want candidate-want-{ci})) (unless (= (length got) (length want)) (error \"candidate count {ci}\")) (cl-loop for g in got for w across want do (unless (and (= (plist-get g :type) (aref w 0)) (= (plist-get g :bytes) (aref w 1)) (= (plist-get g :bpw) (aref w 2)) (= (plist-get g :error) (aref w 3))) (error \"candidate case {ci}: got=%S want=%S\" g w)))))")
        expected = subprocess.run([str(exe), str(raw_path)], input=" ".join(metadata) + "\n",
                                  text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()
        if cursor != len(values):
            raise RuntimeError(f"raw data cursor {cursor} != {len(values)}")
        for ci, line in enumerate(expected):
            records = []
            for field in line.split()[1:]:
                tid, nbytes, bpw, error = field.split(":")
                if tid == "invalid":
                    raise RuntimeError("generated non-block-aligned candidate")
                records.append(f"(vector {tid} {nbytes} {float(bpw)!r} {float(error)!r})")
            forms.insert(4 + ci, f"(defconst candidate-want-{ci} (vector {' '.join(records)}))")
        script = td / "candidate.el"
        script.write_text("\n".join(forms) + f'\n(princ "CANDIDATE SCORES PASS cases={len(cases)}\\n")\n')
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(script)], check=True)
            print(f"{label} candidate score pass: {len(cases)} cases / {len(values)} shared f32 values; seeds={seeds}")

if __name__ == "__main__":
    main()
