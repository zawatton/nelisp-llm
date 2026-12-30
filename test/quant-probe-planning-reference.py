#!/usr/bin/env python3
"""Compare imatrix DKL probe preparation with the b13726 source rules."""
import os
import json
from pathlib import Path
import random
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
SOURCE = r'''#include <cstdio>
#include <iostream>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include "ggml.h"
struct Probe { std::string tensor, type; double dkl; };
static bool names_any(const std::string & tensor, const std::vector<std::string> & names) {
    return std::any_of(names.begin(), names.end(), [&](const std::string & name) {
        return tensor.find(name) != std::string::npos;
    });
}
int main() {
    int ncase; std::cin >> ncase;
    while (ncase--) {
        int target, ni, ne, np; std::string scoring;
        std::cin >> target >> scoring >> ni;
        std::vector<std::string> included(ni);
        for (auto & x : included) std::cin >> x;
        std::cin >> ne; std::vector<std::string> excluded(ne);
        for (auto & x : excluded) std::cin >> x;
        std::cin >> np; std::vector<Probe> probes(np);
        for (auto & p : probes) std::cin >> p.tensor >> p.type >> p.dkl;
        probes.erase(std::remove_if(probes.begin(), probes.end(), [&](const Probe & p) {
            return (!excluded.empty() && names_any(p.tensor, excluded)) ||
                   (!included.empty() && !names_any(p.tensor, included));
        }), probes.end());
        std::vector<Probe> typed;
        for (const auto & p : probes) {
            ggml_type type = GGML_TYPE_COUNT;
            for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
                const char * name = ggml_type_name((ggml_type)i);
                if (name && p.type == name) { type = (ggml_type)i; break; }
            }
            if (type != GGML_TYPE_COUNT) typed.push_back(p);
        }
        if (!target) {
            std::cout << "ignored " << probes.size() << "\n";
        } else if (scoring == "measured" && typed.empty()) {
            std::cout << "ERROR\n";
        } else if (scoring != "estimated" && !typed.empty()) {
            std::cout << "measured " << probes.size() - typed.size();
            for (const auto & p : typed) std::cout << " " << p.tensor << " " << p.type << " " << p.dkl;
            std::cout << "\n";
        } else {
            std::cout << "estimated " << (scoring == "estimated" ? typed.size() : probes.size() - typed.size()) << "\n";
        }
        std::set<std::string> weight_names;
        for (const auto & p : probes) weight_names.insert(p.tensor);
        std::cout << "W";
        for (const auto & name : weight_names) std::cout << " " << name;
        std::cout << "\n";
    }
}
'''

with tempfile.TemporaryDirectory(prefix="nl-probe-plan-") as tmp:
    tmp = Path(tmp)
    cpp, exe = tmp / "reference.cpp", tmp / "reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17",
                    "-I", str(LLAMA / "src/ggml/include"), str(cpp),
                    "-L", str(LLAMA / "build/bin"), "-lggml-base",
                    f"-Wl,-rpath,{LLAMA / 'build/bin'}", "-o", str(exe)], check=True)

    names = ["blk.0.attn_q.weight", "blk.1.ffn_down.weight", "output.weight",
             "blk.2.attn_v.weight", "other.weight"]
    types = ["q4_0", "q8_0", "iq2_xxs", "f16", "not_a_ggml_type"]
    cases = []
    for seed in (11, 29, 7851, 657520, 987654321):
        rng = random.Random(seed)
        for _ in range(80):
            rows = [(rng.choice(names), rng.choice(types), rng.choice((0.0, 0.125, 1.5, 4.0)))
                    for _ in range(rng.randrange(0, 8))]
            include, exclude = rng.choice(([], ["attn"], ["blk."], ["output"])), []
            if rng.randrange(3) == 0:
                include, exclude = [], rng.choice([["ffn"], ["output"], ["attn_v"]])
            target = rng.choice((False, True))
            scoring = rng.choice(("auto", "estimated", "measured"))
            cases.append((rows, include, exclude, target, scoring))

    # Reference adapter follows prepare_imatrix's substring filters, type-name
    # scan, and target-scoring branch directly from b13726 quantize.cpp.
    records = [str(len(cases))]
    for rows, include, exclude, target, scoring in cases:
        fields = ["1" if target else "0", scoring, str(len(include)), *include,
                  str(len(exclude)), *exclude, str(len(rows))]
        for tensor, typ, dkl in rows:
            fields.extend((tensor, typ, str(dkl)))
        records.append(" ".join(fields))
    ref_lines = subprocess.run([str(exe)], input="\n".join(records) + "\n",
                               text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()

    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)",
             "(require 'nl-llm-ggml-types)"]
    for ix, ((rows, include, exclude, target, scoring), ref) in enumerate(zip(cases, ref_lines[::2])):
        matrix_rows = " ".join(
            f"(list :tensor {json.dumps(tensor)} :type {json.dumps(typ)} :dkl {dkl!r})"
            for tensor, typ, dkl in rows)
        matrix = f"(list :entries '((dummy . t)) :probes (list {matrix_rows}))"
        opts = []
        if include: opts += [":included-weights", "(list " + " ".join(json.dumps(x) for x in include) + ")"]
        if exclude: opts += [":excluded-weights", "(list " + " ".join(json.dumps(x) for x in exclude) + ")"]
        if target: opts += [":target-size", "1024"]
        if target: opts += [":target-scoring", json.dumps(scoring)]
        option_form = "(list " + " ".join(opts) + ")"
        parts = ref.split()
        mode = parts[0]
        if mode == "ERROR":
            expected = "ERROR"
            assertion = (f"(unless (condition-case nil (progn (nl-llm-quantize-prepare-probes {matrix} {option_form}) nil) "
                         f"(error t)) (error \"probe case {ix} should error\"))")
        else:
            ignored = int(parts[1])
            if mode == "measured":
                probe_forms = []
                triples = parts[2:]
                for i in range(0, len(triples), 3):
                    probe_forms.append(f"(list :tensor {json.dumps(triples[i])} :type '{triples[i+1]} :dkl {float(triples[i+2])!r})")
                probes_form = "(list " + " ".join(probe_forms) + ")"
            else:
                probes_form = "nil"
            reason = (" :reason 'needs-target" if mode == "ignored" and ignored else
                      " :reason nil" if mode == "ignored" else
                      " :reason 'explicit-estimated" if scoring == "estimated" and mode == "estimated" and ignored else
                      " :reason nil" if mode == "estimated" else "")
            expected_form = f'(list :scoring "{mode}" :probes {probes_form} :ignored-count {ignored}{reason})'
            assertion = (f"(unless (equal (nl-llm-quantize-prepare-probes {matrix} {option_form}) {expected_form}) "
                         f"(error \"probe case {ix} got=%S expected=%S\" "
                         f"(nl-llm-quantize-prepare-probes {matrix} {option_form}) {expected_form}))")
        forms.append(assertion)
        ref_weight_names = ref_lines[2 * ix + 1].split()[1:]
        weight_puts = " ".join(
            f"(puthash {json.dumps(tensor)} [1.0] table)" for tensor, _type, _dkl in rows)
        expected_names = "(list " + " ".join(json.dumps(name) for name in ref_weight_names) + ")"
        forms.append(
            f"(let ((table (make-hash-table :test 'equal))) {weight_puts} "
            f"(let ((filtered (nl-llm-quantize-filter-imatrix-weights table {option_form}))) "
            f"(let (keys) (maphash (lambda (key _value) (push key keys)) filtered) "
            f"(unless (equal (sort keys 'string<) {expected_names}) "
            f"(error \"weight filter case {ix}: %S\" keys)))))")

    forms.append('(unless (condition-case nil '
                 '(progn (nl-llm-quantize-prepare-probes '
                 '(list :entries \'((dummy . t)) :probes nil) '
                 '(list :included-weights (list "attn") '
                 ':excluded-weights (list "ffn") :target-size 1024)) nil) '
                 '(error t)) (error "include/exclude conflict accepted"))')
    forms.append(f'(princ "PROBE PLANNING PASS cases={len(cases)} source=b13726\\n")')
    script = tmp / "probe-tests.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch",
         "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
