#!/usr/bin/env python3
"""Compare target Lagrangian relaxation with the b13726 source expression."""
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
SOURCE = r'''#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>
struct Candidate { uint64_t bytes; float error; };
struct Tensor { float boost; std::vector<Candidate> candidates; };
int main() {
    int cases; std::cin >> cases;
    while (cases--) {
        double mu; int nt; std::cin >> mu >> nt;
        std::vector<Tensor> tensors(nt);
        for (auto & tensor : tensors) {
            int nc; std::cin >> tensor.boost >> nc;
            tensor.candidates.resize(nc);
            for (auto & c : tensor.candidates) std::cin >> c.bytes >> c.error;
        }
        std::vector<int> choices; uint64_t bytes = 0; double cost = 0.0;
        for (const auto & tn : tensors) {
            const double eff_mu = mu / tn.boost;
            int best = 0;
            for (int j = 1; j < (int)tn.candidates.size(); ++j) {
                const double lr = (tn.candidates[j].error - tn.candidates[best].error) +
                    eff_mu * ((double)tn.candidates[j].bytes - (double)tn.candidates[best].bytes) * 8.0;
                if (lr < -1e-12 || (std::abs(lr) <= 1e-12 &&
                                    tn.candidates[j].bytes < tn.candidates[best].bytes)) best = j;
            }
            choices.push_back(best);
            bytes += tn.candidates[best].bytes;
            cost += tn.candidates[best].error;
        }
        std::cout << choices.size();
        for (int choice : choices) std::cout << " " << choice;
        std::cout << " " << bytes << " " << std::setprecision(17) << cost << "\n";
    }
}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

cases = [
    (0.0, []),
    (0.0, [(1.0, [(80, 1.0), (72, 1.0), (64, 2.0)])]),
    (1.0, [(1.0, [(80, 1.0), (72, 0.0), (64, 2.0)])]),
    (0.1, [(2.0, [(80, 2.0), (100, 1.0)]), (0.5, [(40, 3.0), (50, 1.0)])]),
]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(160):
        mu = f32(rng.choice((0.0, 1e-4, 0.01, 0.1, 1.0, 10.0, rng.random() * 5)))
        tensors = []
        for _ in range(rng.randrange(0, 10)):
            boost = f32(rng.choice((0.5, 1.0, 1.25, 2.5, 6.0, rng.uniform(0.25, 8.0))))
            count = rng.randrange(1, 9)
            row = [(rng.randrange(0, 50000), f32(rng.choice((0.0, 0.01, 0.1, 1.0, 10.0,
                                                              rng.uniform(0.0, 30.0)))))
                   for _ in range(count)]
            tensors.append((boost, row))
        cases.append((mu, tensors))

with tempfile.TemporaryDirectory(prefix="nl-target-relax-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "relax-reference.cpp", temp / "relax-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for mu, tensors in cases:
        fields = [repr(mu), str(len(tensors))]
        for boost, row in tensors:
            fields.extend((repr(boost), str(len(row))))
            for size, error in row: fields.extend((str(size), repr(error)))
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records) + "\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((mu, tensors), answer) in enumerate(zip(cases, expected)):
        fields = answer.split()
        n = int(fields[0])
        choices = list(map(int, fields[1:1+n]))
        expected_bytes, expected_cost = fields[1+n], repr(float(fields[2+n]))
        tensor_form = "(list " + " ".join(
            "(list :boost (nl-llm-quantize--round-f32 " + repr(boost) + ") :candidates (list " +
            " ".join("(list :bytes " + str(size) + " :error (nl-llm-quantize--round-f32 " +
                     repr(error) + "))" for size, error in row) + "))"
            for boost, row in tensors) + ")"
        expected_form = (f"(list :choices (list {' '.join(map(str, choices))}) "
                         f":bytes {expected_bytes} :cost {expected_cost})")
        forms.append(
            f"(unless (equal (nl-llm-quantize-target-relaxation {tensor_form} {mu!r}) "
            f"{expected_form}) (error \"relaxation case {ix}\"))")
    forms.append(f'(princ "TARGET RELAXATION PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "relax-test.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch",
         "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
