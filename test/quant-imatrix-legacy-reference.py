#!/usr/bin/env python3
"""Compare legacy imatrix parsing with b13726 common_imatrix_load."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
llama = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
lib = llama / "build/bin"
source = r'''#include <iomanip>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include "imatrix-loader.h"
int main(int argc, char **argv) {
    if (argc == 5 && std::string(argv[1]) == "--merge") {
        common_imatrix first, second;
        if (!common_imatrix_load(argv[2], first) ||
            !common_imatrix_load(argv[3], second)) return 1;
        const int32_t chunk_size = std::atoi(argv[4]);
        std::map<std::string, common_imatrix_entry> merged;
        for (const auto * loaded : {&first, &second}) {
            for (const auto & [name, entry] : loaded->entries) {
                auto & e = merged[name];
                if (e.sums.empty()) {
                    e.sums.resize(entry.sums.size(), 0.0f);
                    e.counts.resize(1, 0);
                }
                if (e.sums.size() != entry.sums.size()) return 2;
                for (size_t i = 0; i < entry.sums.size(); ++i)
                    e.sums[i] += entry.sums[i] * chunk_size;
                for (size_t i = 0; i < e.counts.size(); ++i)
                    e.counts[i] += entry.counts[0] * chunk_size;
                e.activations.clear();
            }
        }
        for (const auto & [name, e] : merged) {
            std::cout << "E\t" << name << "\t" << e.counts.size();
            for (auto v : e.counts) std::cout << "\t" << v;
            std::cout << "\t" << e.sums.size();
            for (auto v : e.sums) {
                uint32_t bits;
                std::memcpy(&bits, &v, sizeof(bits));
                std::cout << "\t" << bits;
            }
            std::cout << "\n";
        }
        return 0;
    }
    common_imatrix m;
    if (argc != 2 || !common_imatrix_load(argv[1], m)) return 1;
    std::cout << "M\t" << m.chunk_count << "\t" << m.is_legacy << "\n";
    for (const auto & d : m.datasets) std::cout << "D\t" << d << "\n";
    for (const auto & [name, e] : m.entries) {
        std::cout << "E\t" << name << "\t" << e.counts.size();
        for (auto v : e.counts) std::cout << "\t" << v;
        std::cout << "\t" << e.sums.size() << std::setprecision(9);
        for (auto v : e.sums) std::cout << "\t" << v;
        std::cout << "\n";
        std::vector<float> values = e.sums;
        if (e.counts[0] > 0) {
            for (auto & v : values) v /= e.counts[0];
        }
        std::cout << "V\t" << name << "\t" << values.size();
        for (auto v : values) {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            std::cout << "\t" << bits;
        }
        std::cout << "\n";
    }
}
'''

def i32(value):
    return struct.pack("<i", value)

def fixture(entries, tail=None):
    data = bytearray(i32(len(entries)))
    for name, calls, sums in entries:
        encoded = name.encode("utf-8")
        data += i32(len(encoded)) + encoded + i32(calls) + i32(len(sums))
        data += struct.pack("<" + "f" * len(sums), *sums)
    if tail is not None:
        count, dataset = tail
        data += i32(count)
        if dataset is not None:
            encoded = dataset.encode("utf-8")
            data += i32(len(encoded)) + encoded
    return bytes(data)

def lisp_string(value):
    return json.dumps(value, ensure_ascii=True)

def lisp_literal(value):
    if isinstance(value, str):
        return lisp_string(value)
    if isinstance(value, (list, tuple)):
        return "(" + " ".join(lisp_literal(item) for item in value) + ")"
    return repr(value)

with tempfile.TemporaryDirectory(prefix="nl-imatrix-legacy-") as directory:
    temp = Path(directory)
    cpp = temp / "imatrix-ref.cpp"
    cpp.write_text(source)
    helper = temp / "imatrix-ref"
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O2", "-I", str(llama / "src/common"),
        "-I", str(llama / "src/ggml/include"), str(cpp), "-L", str(lib),
        f"-Wl,-rpath,{lib}", "-lllama-common", "-lggml-base", "-o", str(helper),
    ], check=True)
    samples = (
        ("no-tail", [("blk.0.attn_q.weight", 7, [0.0, 1.25, -2.5])], None),
        ("chunk-only", [("blk.1.ffn_down.weight", 0, [3.5, 0.25])], (4, None)),
        ("with-dataset", [("a.weight", 5, [1.0, 2.0]),
                           ("z.weight", 2, [-1.0, 0.5, 4.0])], (9, "corpus-A")),
    )
    forms = [";;; -*- lexical-binding: t; -*-", "(require 'nl-llm-quantize)"]
    for label, entries, tail in samples:
        path = temp / f"{label}.dat"
        path.write_bytes(fixture(entries, tail))
        rows = subprocess.run([str(helper), str(path)], text=True,
                              stdout=subprocess.PIPE, check=True).stdout.splitlines()
        meta = rows[0].split("\t")
        chunk_count = int(meta[1])
        datasets = [line.split("\t", 1)[1] for line in rows if line.startswith("D\t")]
        expected_entries = []
        expected_values = {}
        for line in rows:
            cols = line.split("\t")
            if cols[0] == "V":
                expected_values[cols[1]] = [int(x) for x in cols[3:]]
                continue
            if cols[0] != "E":
                continue
            name = cols[1]
            ncounts = int(cols[2])
            counts = [int(x) for x in cols[3:3 + ncounts]]
            pos = 3 + ncounts
            nsums = int(cols[pos])
            sums = [float(x) for x in cols[pos + 1:pos + 1 + nsums]]
            expected_entries.append((name, counts, sums))
        expected_entries = [(*entry, expected_values[entry[0]])
                            for entry in expected_entries]
        forms.append(
            f"(let* ((im (nl-llm-quantize-read-imatrix-legacy {lisp_string(str(path))})) "
            f"(weights (nl-llm-quantize-imatrix-weight-table {lisp_string(str(path))}))) "
            f"(unless (and (eq (plist-get im :format) 'legacy) "
            f"(= (plist-get im :chunk-count) {chunk_count}) "
            f"(equal (plist-get im :datasets) '{lisp_literal(datasets)})) "
            f"(error \"legacy imatrix metadata mismatch: {label}: %S\" im)) "
            f"(unless (= (length (plist-get im :entries)) {len(expected_entries)}) "
            f"(error \"legacy imatrix entries mismatch: {label}\")) "
            f"(dolist (expected '{lisp_literal(expected_entries)}) "
            f"(let* ((entry (assoc (car expected) (plist-get im :entries))) "
            f"(data (cdr entry))) "
            f"(unless (and entry (equal (append (plist-get data :counts) nil) (cadr expected)) "
            f"(equal (append (plist-get data :sums) nil) (caddr expected)) "
            f"(equal (mapcar #'nl-llm-ggml--float-to-f32-bits "
            f"(append (plist-get (nl-llm-quantize-imatrix-normalize-entry data t) :values) nil)) "
            f"(cadddr expected)) "
            f"(equal (mapcar #'nl-llm-ggml--float-to-f32-bits "
            f"(append (gethash (car expected) weights) nil)) (cadddr expected))) "
            f"(error \"legacy imatrix data mismatch: {label} %s\" (car expected))))))")
    first_path = temp / "merge-first.dat"
    second_path = temp / "merge-second.dat"
    first_path.write_bytes(fixture([
        ("shared.weight", 2, [1.0, -2.0]),
        ("left.weight", 1, [4.0]),
    ]))
    second_path.write_bytes(fixture([
        ("shared.weight", 3, [0.5, 5.0]),
        ("right.weight", 8, [2.0, 3.0]),
    ]))
    merged_rows = subprocess.run(
        [str(helper), "--merge", str(first_path), str(second_path), "4"],
        text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()
    expected_merge = []
    for line in merged_rows:
        cols = line.split("\t")
        ncounts = int(cols[2])
        counts = [int(x) for x in cols[3:3 + ncounts]]
        pos = 3 + ncounts
        nsums = int(cols[pos])
        bits = [int(x) for x in cols[pos + 1:pos + 1 + nsums]]
        expected_merge.append((cols[1], counts, bits))
    forms.append(
        f"(let* ((first (nl-llm-quantize-read-imatrix-legacy {lisp_string(str(first_path))})) "
        f"(second (nl-llm-quantize-read-imatrix-legacy {lisp_string(str(second_path))})) "
        f"(merged nil)) "
        f"(dolist (im (list first second)) "
        f"(dolist (entry (plist-get im :entries)) "
        f"(let ((name (car entry))) "
        f"(setq merged (cons (cons name "
        f"(nl-llm-quantize-imatrix-merge-entry (cdr (assoc name merged)) "
        f"(cdr entry) t 4)) (cl-remove name merged :key #'car :test #'string=)))))) "
        f"(dolist (expected '{lisp_literal(expected_merge)}) "
        f"(let ((entry (assoc (car expected) merged))) "
        f"(unless (and entry "
        f"(equal (append (plist-get (cdr entry) :counts) nil) (cadr expected)) "
        f"(equal (mapcar #'nl-llm-ggml--float-to-f32-bits "
        f"(append (plist-get (cdr entry) :values) nil)) (caddr expected))) "
        f"(error \\\"imatrix merge mismatch %s\\\" (car expected))))))")
    forms.append(f'(princ "legacy imatrix PASS cases={len(samples)} entries=4 merge=3\\n")')
    script = temp / "legacy-imatrix.el"
    script.write_text("\n".join(forms) + "\n")
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(root / "lisp"),
         "-L", str(root / "tools"), "-l", str(root / "tools" / "quantize.el")],
        [os.environ.get("NELISP", str(root.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(root / "lisp"), "-L", str(root / "tools"),
         "-l", str(root / "tools" / "quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
