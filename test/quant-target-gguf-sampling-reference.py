#!/usr/bin/env python3
"""Check target row sampling and GGUF row decoding against b13726."""
import os
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
static constexpr uint64_t MAGIC=0xeabada55cafed00dULL;
static uint64_t djb2(const std::string&s){uint64_t h=5381;for(unsigned char c:s)h=(h<<5)+h+c;return h?h:MAGIC;}
static int64_t count(int64_t n,int64_t rows,int64_t n2,bool acts){double budget=(acts?1.0:0.5)*1024.0*1024.0;double scale=std::clamp(std::sqrt((double)std::max<int64_t>(1,rows)/4096.0),0.5,2.0);double slice=budget*scale/std::max<int64_t>(1,n2);int64_t minr=acts?512:256;int64_t tr=std::llround(slice/(double)std::max<int64_t>(1,n));tr=std::max<int64_t>(minr,std::min<int64_t>(tr,std::min<int64_t>(rows,4096)));if(rows<=minr*2)tr=rows;return tr;}
int main(){int n;std::cin>>n;while(n--){std::string name;int64_t cols,rows,slices;int acts;std::cin>>name>>cols>>rows>>slices>>acts;auto c=count(cols,rows,slices,acts);std::cout<<c;for(int64_t s=0;s<slices;++s){std::mt19937 rng((uint32_t)(djb2(name)^MAGIC^(uint64_t)s));int64_t lim=std::max<int64_t>(1,std::min<int64_t>(rows,c));double stride=(double)rows/lim;int64_t off=stride>1.0?std::uniform_int_distribution<int64_t>(0,(int64_t)stride-1)(rng):0;std::cout<<' '<<lim;for(int64_t i=0;i<lim;++i){int64_t r=off+std::llround((double)i*stride);if(r>=rows)break;std::cout<<' '<<r;}}std::cout<<'\n';}}
'''


def u32(n):
    return struct.pack("<I", n)


def u64(n):
    return struct.pack("<Q", n)


def string(value):
    data = value.encode("utf-8")
    return u64(len(data)) + data


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def value_for(case, slice_index, row, column):
    return f32((case + 1) * 0.125 + slice_index * 0.01 + row * 0.0005 + column * 0.0001)


def fixture(path, cases):
    kv = string("general.alignment") + u32(4) + u32(64)
    definitions = []
    payload = bytearray()
    for case, (name, columns, rows, slices, _acts) in enumerate(cases):
        relative = (len(payload) + 63) // 64 * 64
        payload.extend(b"\0" * (relative - len(payload)))
        raw = bytearray()
        for slice_index in range(slices):
            for row in range(rows):
                for column in range(columns):
                    raw += struct.pack("<f", value_for(case, slice_index, row, column))
        definitions.append((name, columns, rows, slices, relative, len(raw)))
        payload.extend(raw)
    table = bytearray()
    for name, columns, rows, slices, offset, _size in definitions:
        dims = [columns, rows] + ([slices] if slices > 1 else [])
        table += string(name) + u32(len(dims))
        table += b"".join(u64(dim) for dim in dims) + u32(0) + u64(offset)
    header = b"GGUF" + u32(3) + u64(len(definitions)) + u64(1) + kv + table
    data_start = (len(header) + 63) // 64 * 64
    path.write_bytes(header + b"\0" * (data_start - len(header)) + payload)


def elisp_number(value):
    return repr(value)


def main():
    cases = [
        ("sample.0.attn_q.weight", 32, 257, 1, False),
        ("sample.1.attn_k.weight", 32, 513, 1, True),
        ("sample.2.ffn_up.weight", 1024, 1200, 1, False),
        ("sample.3.attn_q.weight", 1024, 1200, 1, True),
        ("sample.4.ffn_down.weight", 512, 2000, 2, False),
        ("sample.5.attn_v.weight", 64, 300, 3, True),
    ]
    with tempfile.TemporaryDirectory(prefix="nl-quant-target-gguf-sampling-") as td:
        td = Path(td)
        model = td / "sample.gguf"
        fixture(model, cases)
        cpp = td / "sample.cpp"
        exe = td / "sample"
        cpp.write_text(SOURCE)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        str(cpp), "-o", str(exe)], check=True)
        lines = [str(len(cases))]
        lines.extend("%s %d %d %d %d" % (name, cols, rows, slices, int(acts))
                     for name, cols, rows, slices, acts in cases)
        reference = subprocess.run([str(exe)], input="\n".join(lines) + "\n",
                                   text=True, stdout=subprocess.PIPE,
                                   check=True).stdout.splitlines()
        forms = [";;; -*- lexical-binding: t; -*-",
                 "(require 'nl-llm-quantize)",
                 f"(setq test-directory (nl-llm-quantize-read-gguf-directory {json.dumps(str(model))}))"]
        for case_index, (case, line) in enumerate(zip(cases, reference)):
            name, columns, rows, slices, acts = case
            data = list(map(int, line.split()))
            sample_count = data[0]
            at = 1
            expected_indices = []
            for _ in range(slices):
                size = data[at]
                at += 1
                expected_indices.append(data[at:at + size])
                at += size
            indices_form = "(" + " ".join(
                "[" + " ".join(map(str, selected)) + "]"
                for selected in expected_indices) + ")"
            values = [f32(0.5 + column / 100.0) for column in range(columns)] if case_index == 0 else None
            activations = [f32(-0.25 + column / 200.0) for column in range(columns)] if case_index == 0 else None
            values_form = "[" + " ".join(map(elisp_number, values)) + "]" if values else "nil"
            activations_form = "[" + " ".join(map(elisp_number, activations)) + "]" if activations else "nil"
            forms.append(
                f"(let* ((tensor (cl-find {json.dumps(name)} (plist-get test-directory :tensors) :key (lambda (item) (plist-get item :name)) :test #'equal)) "
                f"(got (nl-llm-quantize-target-sample-gguf-tensor test-directory tensor {'t' if acts else 'nil'} {values_form} {activations_form})) "
                f"(got-slices (plist-get got :slices))) "
                f"(unless (equal (plist-get got :indices) '{indices_form}) (error \"GGUF sample indices case {case_index}\")) "
                f"(unless (= (plist-get got :rows-per-slice) {sample_count}) (error \"GGUF target sample budget case {case_index}\")) "
                f"(unless (= (length got-slices) {slices}) (error \"GGUF slice count case {case_index}\")) "
                f"(cl-loop for slice-index from 0 below {slices} for slice in got-slices for selected in '{indices_form} do "
                f"(unless (and (= (plist-get slice :n-rows) {rows}) "
                f"(= (plist-get slice :sampled-rows) (length selected))) "
                f"(error \"GGUF tensor/sample row counts case {case_index}\")) "
                f"(unless (= (length (plist-get slice :rows)) (length selected)) (error \"GGUF sampled rows case {case_index}\")) "
                f"(cl-loop for row-index in selected for vector in (plist-get slice :rows) do "
                f"(cl-loop for actual across vector for column from 0 for expected = (nl-llm-quantize--round-f32 (+ {elisp_number((case_index + 1) * .125)} (* slice-index {elisp_number(.01)}) (* row-index {elisp_number(.0005)}) (* column {elisp_number(.0001)}))) unless (= actual expected) do (error \"GGUF row value case {case_index}, row %d col %d: got=%S want=%S\" row-index column actual expected)))))")
            if values:
                forms.append(
                    f"(let* ((side-tensor (cl-find {json.dumps(name)} (plist-get test-directory :tensors) :key (lambda (item) (plist-get item :name)) :test #'equal)) "
                    f"(side-result (nl-llm-quantize-target-sample-gguf-tensor test-directory side-tensor t {values_form} {activations_form})) "
                    "(side-slices (plist-get side-result :slices)) "
                    f"(scored (nl-llm-quantize-target-score-gguf-tensor test-directory side-tensor '(\"q4_0\" \"q8_0\") {values_form} {activations_form}))) "
                    f"(unless (and (equal (plist-get (car side-slices) :values) {values_form}) "
                    f"(equal (plist-get (car side-slices) :activations) {activations_form})) "
                    "(error \"GGUF target side data broadcast\")) "
                    "(unless (and (= (length (plist-get scored :candidates)) 2) "
                    f"(= (plist-get (car (plist-get scored :candidates)) :bytes) (* {rows} 18)) "
                    f"(= (plist-get (cadr (plist-get scored :candidates)) :bytes) (* {rows} 34)) "
                    "(equal (plist-get scored :candidates) "
                    f"(nl-llm-quantize-target-score-candidates {json.dumps(name)} side-slices '(\"q4_0\" \"q8_0\")))) "
                    "(error \"GGUF sampled rows did not feed target scorer\")))")
        forms.append(
            "(let* ((score-directory (copy-sequence test-directory)) "
            "(_ (setq score-directory (plist-put score-directory :tensors "
            "(cl-subseq (plist-get test-directory :tensors) 0 2)))) "
            "(all-scores (nl-llm-quantize-target-score-gguf-directory "
            "score-directory '(\"q4_0\" \"q8_0\") nil nil nil nil "
            "'(:mix-context (:architecture \"llama\")))) "
            "(plan (nl-llm-quantize-target-plan-gguf-directory "
            "score-directory '(:target-size 20000 "
            ":mix-context (:architecture \"llama\")) all-scores)) "
            "(pinned-plan (nl-llm-quantize-target-plan-gguf-directory "
            "score-directory '(:target-size 20000 "
            ":mix-context (:architecture \"llama\")) (cdr all-scores) "
            "(list (list :name (plist-get (car all-scores) :name) "
            ":type \"q4_0\")))) "
            f"(converted (nl-llm-quantize-convert-gguf-file score-directory {json.dumps(str(td / 'target.gguf'))} \"q4_0\" nil "
            "(list :target-size 20000 :mix-context '(:architecture \"llama\") "
            ":target-selections (plist-get plan :target-selections)) nil)) "
            "(tensors (plist-get score-directory :tensors))) "
            "(unless (= (length all-scores) 2) "
            "(error \"GGUF directory target scorer tensor count\")) "
            "(cl-loop for score in all-scores for tensor in tensors do "
            "(let ((direct (nl-llm-quantize-target-score-gguf-tensor "
            "score-directory tensor '(\"q4_0\" \"q8_0\")))) "
            "(unless (and (equal (plist-get score :name) (plist-get tensor :name)) "
            "(= (plist-get score :n-elements) (plist-get tensor :elements)) "
            "(equal (plist-get score :indices) (plist-get direct :indices)) "
            "(equal (plist-get score :candidates) (plist-get direct :candidates))) "
            "(error \"GGUF directory target scorer composition\")))) "
            "(unless (and (= (length (plist-get plan :candidates)) 2) "
            "(<= (plist-get plan :total-bytes) 20000) "
            "(= (length (plist-get plan :choices)) 2) "
            "(= (plist-get plan :metadata-bytes) "
            "(plist-get score-directory :data-start)) "
            "(= (plist-get plan :nonquant-bytes) 0)) "
            "(error \"GGUF directory target planning\")) "
            "(unless (and (= (length (plist-get pinned-plan :candidates)) 1) "
            "(= (plist-get pinned-plan :pinned-bytes) (* 257 18)) "
            "(equal (plist-get (car (plist-get pinned-plan :target-selections)) :name) "
            "(plist-get (cadr all-scores) :name))) "
            "(error \"GGUF directory pinned target accounting\")) "
            "(cl-loop for tensor in (plist-get converted :tensors) "
            "for choice in (plist-get plan :target-selections) do "
            "(unless (and (equal (plist-get tensor :name) (plist-get choice :name)) "
            "(= (plist-get tensor :type-id) (plist-get choice :type))) "
            "(error \"GGUF plan-to-file selection handoff\"))))")
        forms.append(
            "(let* ((auto-directory (copy-sequence test-directory)) "
            "(_ (setq auto-directory (plist-put auto-directory :tensors "
            "(list (car (plist-get test-directory :tensors)))))) "
            "(tensor-name (plist-get (car (plist-get auto-directory :tensors)) :name)) "
            "(imatrix (list :format 'legacy :entries "
            "(list (cons tensor-name (list :counts [1] :sums "
            "(make-vector 32 1.0)))) "
            " :probes (list (list :tensor tensor-name :type \"q4_0\" :dkl 0.1)))) "
            "(model-plan (nl-llm-quantize-target-plan-gguf-model "
            "auto-directory '(:target-size 8000 "
            ":target-scoring \"measured\" :mix-context (:architecture \"llama\")) imatrix))) "
            "(unless (and (equal (plist-get model-plan :scoring-mode) \"measured\") "
            "(= (length (plist-get model-plan :target-selections)) 1) "
            "(equal (plist-get (car (plist-get model-plan :target-selections)) :name) "
            "tensor-name) (<= (plist-get model-plan :total-bytes) 8000) "
            "(= (plist-get model-plan :ignored-probe-count) 0) "
            "(= (length (plist-get model-plan :probe-scales)) 1) "
            "(null (plist-get model-plan :unprobed-tensors))) "
            "(error \"GGUF model-level target planning\")))")
        main = td / "sample.el"
        main.write_text("\n".join(forms) + '\n(princ "GGUF TARGET SAMPLE PASS\\n")\n')
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(main)], check=True)
            print(f"{label} sampled GGUF tensor pass: {len(cases)} tensor shapes")


if __name__ == "__main__":
    main()
