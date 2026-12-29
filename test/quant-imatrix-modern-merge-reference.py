#!/usr/bin/env python3
"""Compare modern imatrix entry merging with the b13726 merge loop."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
lib = llama / "build/bin"
source = r'''#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
struct Entry {
    std::vector<float> values;
    std::vector<int64_t> counts;
    std::vector<float> activations;
};
struct Loaded {
    std::vector<float> sums;
    std::vector<int64_t> counts;
    std::vector<float> activations;
};
static bool merge_entry(Entry & e, const Loaded & entry) {
    const int64_t nval = (int64_t) entry.sums.size();
    const int64_t ncounts = (int64_t) entry.counts.size();
    const int64_t nact = (int64_t) entry.activations.size();
    const bool first_contribution = e.values.empty();
    if (e.values.empty()) e.values.resize(nval, 0.0f);
    else if ((int64_t)e.values.size() != nval) return false;
    if (e.counts.empty()) e.counts.resize(ncounts, 0);
    else if (e.counts.size() == 1 && ncounts > 1) e.counts.resize(ncounts, e.counts[0]);
    else if ((int64_t)ncounts != (int64_t)e.counts.size()) return false;
    for (int64_t j = 0; j < nval; ++j) e.values[j] += entry.sums[j];
    for (int64_t j = 0; j < ncounts; ++j) e.counts[j] += entry.counts[j];
    if (nact > 0 && (first_contribution || !e.activations.empty())) {
        if (nact != nval) return false;
        if (e.activations.empty()) e.activations.resize(nact, 0.0f);
        else if ((int64_t)nact != (int64_t)e.activations.size()) return false;
        for (int64_t j = 0; j < nact; ++j) e.activations[j] += entry.activations[j];
    } else e.activations.clear();
    return true;
}
static void print(const char * name, bool ok, const Entry & e) {
    std::cout << name << "\t" << ok << "\t" << e.counts.size();
    for (auto x : e.counts) std::cout << "\t" << x;
    std::cout << "\t" << e.values.size();
    for (float x : e.values) { uint32_t b; std::memcpy(&b, &x, 4); std::cout << "\t" << b; }
    std::cout << "\t" << e.activations.size();
    for (float x : e.activations) { uint32_t b; std::memcpy(&b, &x, 4); std::cout << "\t" << b; }
    std::cout << "\n";
}
int main() {
    Entry a;
    Loaded a1{{1.25f, -2.0f, 3.0f, 4.0f}, {2, 0}, {5.0f, -6.0f, 7.0f, 8.0f}};
    print("first", merge_entry(a, a1), a);
    Entry b{{10.0f, 20.0f, 30.0f, 40.0f}, {3}, {100.0f, 200.0f, 300.0f, 400.0f}};
    Loaded b2{{0.5f, 1.5f, 2.5f, 3.5f}, {1, 2}, {0.25f, -0.25f, 0.5f, -0.5f}};
    print("expand", merge_entry(b, b2), b);
    Entry c{{1.0f, 2.0f}, {1}, {9.0f, 10.0f}};
    Loaded c3{{3.0f, 4.0f}, {1}, {}};
    print("clear", merge_entry(c, c3), c);
    Entry d{{1.0f, 2.0f}, {1}, {}};
    Loaded d4{{3.0f, 4.0f, 5.0f}, {1}, {}};
    print("mismatch", merge_entry(d, d4), d);
}
'''

def vec(values):
    return "[" + " ".join(str(x) for x in values) + "]"

def seq(values):
    return "(" + " ".join(str(x) for x in values) + ")"

with tempfile.TemporaryDirectory(prefix="nl-imatrix-modern-merge-") as directory:
    temp = Path(directory)
    cpp = temp / "merge-ref.cpp"
    helper = temp / "merge-ref"
    cpp.write_text(source)
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O2", str(cpp), "-o", str(helper),
    ], check=True)
    rows = subprocess.run([str(helper)], text=True, stdout=subprocess.PIPE,
                          check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for line in rows:
        cols = line.split("\t")
        name, ok = cols[:2]
        ncounts = int(cols[2])
        counts = [int(x) for x in cols[3:3 + ncounts]]
        pos = 3 + ncounts
        nvalues = int(cols[pos])
        value_bits = [int(x) for x in cols[pos + 1:pos + 1 + nvalues]]
        pos += 1 + nvalues
        nacts = int(cols[pos])
        act_bits = [int(x) for x in cols[pos + 1:pos + 1 + nacts]]
        cases = {
            "first": (None,
                      {"sums": [1.25, -2.0, 3.0, 4.0], "counts": [2, 0],
                       "activations": [5.0, -6.0, 7.0, 8.0]}),
            "expand": ({"values": [10.0, 20.0, 30.0, 40.0], "counts": [3],
                        "activations": [100.0, 200.0, 300.0, 400.0]},
                       {"sums": [0.5, 1.5, 2.5, 3.5], "counts": [1, 2],
                        "activations": [0.25, -0.25, 0.5, -0.5]}),
            "clear": ({"values": [1.0, 2.0], "counts": [1], "activations": [9.0, 10.0]},
                      {"sums": [3.0, 4.0], "counts": [1], "activations": []}),
        }
        if name == "mismatch":
            forms.append("(unless (condition-case nil "
                         "(progn (nl-llm-quantize-imatrix-merge-entry "
                         "'(:values [1.0 2.0] :counts [1] :activations []) "
                         "'(:sums [3.0 4.0 5.0] :counts [1] :activations []) nil 0) nil) "
                         "(error t)) (error \"merge size mismatch was accepted\"))")
            continue
        current, loaded = cases[name]
        current_lisp = "nil" if current is None else (
            f"'(:values {vec(current['values'])} :counts {vec(current['counts'])} "
            f":activations {vec(current['activations'])})")
        loaded_lisp = (f"'(:sums {vec(loaded['sums'])} :counts {vec(loaded['counts'])} "
                       f":activations {vec(loaded['activations'])})")
        forms.append(
            f"(let ((entry (nl-llm-quantize-imatrix-merge-entry {current_lisp} "
            f"{loaded_lisp} nil 0))) "
            f"(unless (and (equal (append (plist-get entry :counts) nil) '{seq(counts)}) "
            f"(equal (mapcar #'nl-llm-ggml--float-to-f32-bits "
            f"(append (plist-get entry :values) nil)) '{seq(value_bits)}) "
            f"(equal (mapcar #'nl-llm-ggml--float-to-f32-bits "
            f"(append (plist-get entry :activations) nil)) '{seq(act_bits)})) "
            f"(error \"modern merge mismatch: {name}\")))")
    forms.append('(princ "IMATRIX MODERN MERGE PASS cases=4\\n")')
    script = temp / "merge.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
