#!/usr/bin/env python3
"""Compare cached target-candidate restoration with b13726 cache behavior."""
import os
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
struct Tensor { std::string name; uint64_t n, bytes; int type; };
struct Candidate { int type; float bpw; uint64_t bytes; double error; };
static uint32_t u32(FILE *f) { uint32_t x; if (fread(&x,4,1,f)!=1) exit(2); return x; }
static uint64_t u64(FILE *f) { uint64_t x; if (fread(&x,8,1,f)!=1) exit(2); return x; }
static int32_t i32(FILE *f) { int32_t x; if (fread(&x,4,1,f)!=1) exit(2); return x; }
static std::string str(FILE *f) { uint32_t n=u32(f); std::string s(n,'\0'); if(fread(s.data(),1,n,f)!=n) exit(2); return s; }
int main(int argc,char **argv) {
    FILE *f=fopen(argv[1],"rb"); if(!f) return 2;
    uint32_t cases=u32(f);
    while(cases--) {
        std::unordered_map<std::string,Tensor> tensors;
        for(uint32_t i=0,n=u32(f);i<n;++i) { Tensor t; t.name=str(f); t.n=u64(f); t.type=i32(f); t.bytes=u64(f); tensors[t.name]=t; }
        struct Record { std::string name; std::vector<Candidate> candidates; };
        std::vector<Record> records;
        for(uint32_t i=0,n=u32(f);i<n;++i) { Record r; r.name=str(f); for(uint32_t j=0,m=u32(f);j<m;++j) { Candidate c; c.type=i32(f); if(fread(&c.bpw,4,1,f)!=1) return 3; c.bytes=u64(f); if(fread(&c.error,8,1,f)!=1) return 3; r.candidates.push_back(c); } records.push_back(r); }
        std::unordered_set<int> ignored; for(uint32_t i=0,n=u32(f);i<n;++i) ignored.insert(i32(f));
        std::unordered_set<std::string> locked; for(uint32_t i=0,n=u32(f);i<n;++i) locked.insert(str(f));
        std::unordered_set<std::string> seen;
        std::vector<Record> output;
        for(auto &r:records) {
            auto it=tensors.find(r.name); if(it==tensors.end() || !seen.insert(r.name).second) continue;
            r.candidates.erase(std::remove_if(r.candidates.begin(),r.candidates.end(),[&](const Candidate &c){return ignored.count(c.type);}),r.candidates.end());
            if(r.candidates.empty() && locked.count(r.name)) r.candidates.push_back({it->second.type, (float)(it->second.bytes*8.0/it->second.n),it->second.bytes,0.0});
            if(r.candidates.empty()) { puts("ERR"); goto next; }
            output.push_back(r);
        }
        printf("OK %zu",output.size());
        for(auto &r:output) { auto &t=tensors.at(r.name); printf(" %s %llu %zu",r.name.c_str(),(unsigned long long)t.n,r.candidates.size()); for(auto &c:r.candidates) printf(" %d %llu %.17g",c.type,(unsigned long long)c.bytes,c.error); }
        puts("");
        next:;
    }
    fclose(f);
}
'''

def pack_string(value):
    raw = value.encode()
    return struct.pack("<I", len(raw)) + raw

cases = []
for seed in (11, 657520, 7851, 987654321):
    rng = random.Random(seed)
    for ix in range(24):
        tensor_count = rng.randrange(1, 6)
        tensors = []
        for ti in range(tensor_count):
            tensors.append((f"tensor-{ti}", rng.randrange(32, 4096),
                            rng.choice((2, 3, 6, 7)), rng.randrange(128, 8192)))
        records = []
        for ti in range(rng.randrange(1, tensor_count + 2)):
            name = f"tensor-{ti}" if ti < tensor_count else "missing"
            candidates = []
            for _ in range(rng.randrange(1, 6)):
                candidates.append((rng.choice((2, 3, 6, 7, 8, 9, 10, 11, 12,
                                               13, 14, 15, 16, 17, 18)),
                                   rng.uniform(0.5, 8.0), rng.randrange(64, 8192),
                                   rng.uniform(0.0, 10.0)))
            records.append((name, candidates))
        ignored = rng.sample([2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
                             rng.randrange(0, 5))
        locked = [f"tensor-{ti}" for ti in range(tensor_count) if rng.randrange(3) == 0]
        if ix % 8 == 0:
            records[0] = ("tensor-0", [(2, 4.0, 192, 0.5)])
            ignored, locked = [2], ["tensor-0"]
        elif ix % 8 == 1:
            records[0] = ("tensor-0", [(2, 4.0, 192, 0.5)])
            ignored, locked = [2], []
        elif ix % 8 == 2:
            records.append(records[0])
        cases.append((tensors, records, ignored, locked))

with tempfile.TemporaryDirectory(prefix="nl-quant-state-cache-") as temp:
    temp = Path(temp)
    source, exe = temp / "cache-reference.cpp", temp / "cache-reference"
    source.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    str(source), "-o", str(exe)], check=True)
    data = bytearray(struct.pack("<I", len(cases)))
    for tensors, records, ignored, locked in cases:
        data += struct.pack("<I", len(tensors))
        for name, n, kind, size in tensors:
            data += pack_string(name) + struct.pack("<QiQ", n, kind, size)
        data += struct.pack("<I", len(records))
        for name, candidates in records:
            data += pack_string(name) + struct.pack("<I", len(candidates))
            for kind, bpw, size, error in candidates:
                data += struct.pack("<ifQd", kind, bpw, size, error)
        data += struct.pack("<I", len(ignored))
        for kind in ignored:
            data += struct.pack("<i", kind)
        data += struct.pack("<I", len(locked))
        for name in locked:
            data += pack_string(name)
    input_path = temp / "cases.bin"
    input_path.write_bytes(data)
    expected = subprocess.run([str(exe), str(input_path)], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()

    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((tensors, records, ignored, locked), answer) in enumerate(zip(cases, expected)):
        directory_tensors = " ".join(
            f'(list :name {json.dumps(name)} :elements {n} :type {kind} :byte-size {size})'
            for name, n, kind, size in tensors)
        record_forms = []
        for name, candidates in records:
            candidate_forms = " ".join(
                f'(list :type (intern (plist-get (nl-llm-ggml-type {kind}) :name)) '
                f':bpw {bpw!r} :bytes {size} :error {error!r})'
                for kind, bpw, size, error in candidates)
            record_forms.append(f'(list :name {json.dumps(name)} :candidates (list {candidate_forms}))')
        state = "(list :records (list " + " ".join(record_forms) + "))"
        ignores = "'(" + " ".join(map(str, ignored)) + ")"
        locks = "'(" + " ".join(json.dumps(name) for name in locked) + ")"
        if answer == "ERR":
            check = f'''(unless (condition-case nil
                        (progn (nl-llm-quantize-target-cached-scores
                                (list :tensors (list {directory_tensors})) {state} {ignores} {locks})
                               nil)
                      (error t)) (error "cached score error case {ix}"))'''
        else:
            fields = answer.split(); count = int(fields[1]); pos = 2; out_forms = []
            for _ in range(count):
                name = fields[pos]; n = int(fields[pos + 1]); nc = int(fields[pos + 2]); pos += 3
                cands = []
                for _ in range(nc):
                    kind, size, error = int(fields[pos]), int(fields[pos + 1]), float(fields[pos + 2]); pos += 3
                    cands.append(f'({kind} {size} {error!r})')
                out_forms.append(f'({json.dumps(name)} {n} ({" ".join(cands)}))')
            expected_form = "'(" + " ".join(out_forms) + ")"
            check = f'''(let* ((actual (nl-llm-quantize-target-cached-scores
                         (list :tensors (list {directory_tensors})) {state} {ignores} {locks}))
                     (got (mapcar (lambda (score)
                                    (list (plist-get score :name)
                                          (plist-get score :n-elements)
                                          (mapcar (lambda (candidate)
                                                    (list (plist-get candidate :type)
                                                          (plist-get candidate :bytes)
                                                          (plist-get candidate :error)))
                                                  (plist-get score :candidates)))) actual)))
                (unless (equal got {expected_form})
                  (error "cached score case {ix}: %S expected=%S" got {expected_form})))'''
        forms.append(check)
    forms.append(f'(princ "TARGET STATE CACHE PASS cases={len(cases)} source=b13726-cache-hit\\n")')
    script = temp / "cache-test.el"
    script.write_text("\n".join(forms) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        print(label, flush=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"), "-l", str(script)],
                       check=True)
