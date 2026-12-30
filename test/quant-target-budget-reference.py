#!/usr/bin/env python3
"""Compare the target byte-budget boundary against b13726 llama-quant.cpp."""
import json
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
#include <iostream>
#include <vector>
int main() {
    int count; std::cin >> count;
    while (count--) {
        int size_mode, nrows; double target; uint64_t ne, nq, meta, pinned, pinned_min;
        std::cin >> size_mode >> target >> ne >> nq >> meta >> pinned >> pinned_min >> nrows;
        std::vector<std::vector<uint64_t>> candidates(nrows);
        for (auto & row : candidates) {
            int n; std::cin >> n; row.resize(n);
            for (auto & bytes : row) std::cin >> bytes;
        }
        uint64_t min_total = 0, max_total = 0;
        for (const auto & row : candidates) { min_total += row.front(); max_total += row.back(); }
        uint64_t fixed = nq + pinned + (size_mode ? meta : 0);
        uint64_t requested = size_mode ? (uint64_t)target : (uint64_t)std::llround(target * (double)ne / 8.0);
        uint64_t minimum = fixed + min_total;
        uint64_t unpinned_minimum = minimum - pinned + pinned_min;
        bool clamped = requested < minimum;
        if (clamped && requested >= unpinned_minimum) {
            std::cout << "ERROR\n";
            continue;
        }
        uint64_t budget = clamped ? min_total : requested - fixed;
        std::cout << "OK " << requested << " " << fixed << " " << minimum << " "
                  << max_total << " " << unpinned_minimum << " " << clamped << " " << budget << "\n";
    }
}
'''

def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

cases = [
    ("bpw", 0.0, 1024, 10, 77, [], 0, 0),
    ("bpw", 4.5, 1024, 12, 80, [[10, 20, 40], [5, 15]], 0, 0),
    ("size", 1, 1024, 12, 80, [[10, 20], [5, 15]], 0, 0),
    ("size", 100, 1024, 12, 80, [[10, 20], [5, 15]], 20, 5),
    # Below the total minimum but below the pin-reachable threshold: clamp.
    ("size", 90, 1024, 12, 80, [[10, 20], [5, 15]], 20, 5),
    # Below total minimum but at/above unpinned minimum: source rejects.
    ("size", 120, 1024, 12, 80, [[10, 20], [5, 15]], 40, 5),
]
for seed in (11, 29, 7851, 657520, 987654321):
    rng = random.Random(seed)
    for _ in range(160):
        mode = rng.choice(("bpw", "size"))
        ne = rng.randrange(1, 1_000_000)
        nq, meta = rng.randrange(0, 1000), rng.randrange(0, 1000)
        rows = []
        for _ in range(rng.randrange(0, 9)):
            start = rng.randrange(0, 5000)
            row = [start]
            for _ in range(rng.randrange(0, 5)):
                row.append(row[-1] + rng.randrange(0, 9000))
            rows.append(row)
        pinned = rng.randrange(0, 50000)
        pinned_min = rng.randrange(0, pinned + 1)
        if mode == "bpw":
            target = f32(rng.choice((0.0, 0.01, 1.5, 2.0, 4.25, 8.5, 16.0,
                                     rng.uniform(0.0, 16.0))))
        else:
            # Span below-minimum, interior, and above-maximum requests.
            target = rng.randrange(0, nq + meta + pinned + 100000)
        cases.append((mode, target, ne, nq, meta, rows, pinned, pinned_min))

with tempfile.TemporaryDirectory(prefix="nl-target-budget-") as temp:
    temp = Path(temp)
    cpp, exe = temp / "budget-reference.cpp", temp / "budget-reference"
    cpp.write_text(SOURCE)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(cpp), "-o", str(exe)], check=True)
    records = [str(len(cases))]
    for mode, target, ne, nq, meta, rows, pinned, pinned_min in cases:
        fields = ["1" if mode == "size" else "0", repr(target), str(ne), str(nq),
                  str(meta), str(pinned), str(pinned_min), str(len(rows))]
        for row in rows: fields.extend((str(len(row)), *(str(x) for x in row)))
        records.append(" ".join(fields))
    expected = subprocess.run([str(exe)], input="\n".join(records) + "\n", text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize-options)"]
    for ix, ((mode, target, ne, nq, meta, rows, pinned, pinned_min), answer) in enumerate(zip(cases, expected)):
        option = f"(list :target-{mode} {target!r})"
        row_form = "(list " + " ".join("(list " + " ".join(map(str, row)) + ")" for row in rows) + ")"
        if answer == "ERROR":
            forms.append(
                f"(unless (condition-case nil (progn (nl-llm-quantize-target-budget "
                f"{option} {ne} {nq} {meta} {row_form} {pinned} {pinned_min}) nil) "
                f"(error t)) (error \"budget case {ix} should reject\"))")
            continue
        fields = answer.split()
        expected_form = (f"(list :requested-bytes {fields[1]} :fixed-bytes {fields[2]} "
                         f":min-total-bytes {fields[3]} :max-variable-bytes {fields[4]} "
                         f":unpinned-min-bytes {fields[5]} :clamped {'t' if fields[6] == '1' else 'nil'} "
                         f":budget-bytes {fields[7]})")
        forms.append(
            f"(unless (equal (nl-llm-quantize-target-budget {option} {ne} {nq} {meta} "
            f"{row_form} {pinned} {pinned_min}) {expected_form}) "
            f"(error \"budget case {ix}\"))")
    forms.append(f'(princ "TARGET BUDGET PASS cases={len(cases)} source=b13726\\n")')
    script = temp / "budget-test.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch",
         "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools/quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
