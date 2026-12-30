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


def extract_function(source, signature):
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise RuntimeError(f"unterminated reference function {signature}")


def remap_cases():
    cases = [
        ("blk.1.attn_q.weight", {}),
        ("blk.1.attn_q.weight", {1: "1"}),
        ("blk.1.attn_q.weight", {7: "1"}),
        ("blk.3.attn_q.weight", {2: "3", 9: "1"}),
        ("blk.2.attn_q.weight", {2: "", 4: "1"}),
        ("blk.2.attn_q.weight", {2: "1", 4: "1"}),
        ("attention.blk.1.extra.blk.2.weight", {7: "1", 8: "2"}),
        ("token_embd.weight", {1: "0"}),
        ("blk.01.attn_q.weight", {1: "1"}),
    ]
    seeds = (0, 1, 2, 3, 4, 5, 7, 11, 17, 29, 33, 64, 99, 100,
             257, 1024, 2581, 4099, 7851, 918273, 271828, 424242,
             657520, 8675309, 20250308)
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(50):
            mapping = {key: rng.choice(("", str(rng.randrange(0, 20))))
                       for key in rng.sample(range(20), rng.randrange(0, 9))}
            if rng.randrange(5) == 0:
                name = f"tensor.blk.{rng.randrange(0, 20)}.weight"
            elif rng.randrange(4) == 0:
                name = f"tensor.blk.{rng.randrange(0, 20)}.a.blk.{rng.randrange(0, 20)}.weight"
            else:
                name = f"tensor.{rng.choice(('attn_q', 'ffn_up', 'output'))}.weight"
            cases.append((name, mapping))
    return cases, seeds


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
            "(auto-tensor (copy-sequence (car (plist-get test-directory :tensors)))) "
            "(_ (setq auto-tensor (plist-put auto-tensor :name \"blk.1.attn_q.weight\"))) "
            "(_ (setq auto-directory (plist-put auto-directory :tensors "
            "(list auto-tensor)))) "
            "(tensor-name (plist-get (car (plist-get auto-directory :tensors)) :name)) "
            "(imatrix-name \"blk.2.attn_q.weight\") "
            "(imatrix (list :format 'legacy :entries "
            "(list (cons imatrix-name (list :counts [1] :sums "
            "(make-vector 32 1.0)))) "
            " :probes (list (list :tensor imatrix-name :type \"q4_0\" :dkl 0.1)))) "
            f"(model-output (nl-llm-quantize-gguf-file auto-directory {json.dumps(str(td / 'target-model.gguf'))} \"q4_0\" nil "
            "'(:target-size 8000 :target-scoring \"measured\" "
            ":layer-map ((2 . \"1\")) :mix-context (:architecture \"llama\")) "
            "imatrix)) "
            "(model-plan (plist-get model-output :target-plan))) "
            "(unless (and (equal (plist-get model-plan :scoring-mode) \"measured\") "
            "(= (length (plist-get model-plan :target-selections)) 1) "
            "(equal (plist-get (car (plist-get model-plan :target-selections)) :name) "
            "tensor-name) (<= (plist-get model-plan :total-bytes) 8000) "
            "(= (plist-get model-plan :ignored-probe-count) 0) "
            "(= (length (plist-get model-plan :probe-scales)) 1) "
            "(null (plist-get model-plan :unprobed-tensors)) "
            f"(equal (plist-get model-output :path) {json.dumps(str(td / 'target-model.gguf'))}) "
            "(= (length (plist-get model-output :resolved-types)) 1)) "
            "(error \"GGUF model-level plan and conversion\")))")

        # Compare the layer-name remap with the exact b13726 function. The
        # C++ map is ordered by its integer key; random input order therefore
        # also exercises duplicate replacement values and first-key wins.
        llama_source = (Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) /
                        "src/src/llama-quant.cpp").read_text()
        remap = extract_function(llama_source, "static std::string remap_imatrix(")
        remap = remap.replace(
            'GGML_ABORT("\\n%s: imatrix mapping error for %s\\n", __func__, orig_name.c_str());',
            'throw std::runtime_error("mapping error");')
        remap_source = '''#include <iostream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
''' + remap + r'''
int main() {
  int count; std::cin >> count;
  while (count--) {
    std::string name; int n; std::cin >> name >> n;
    std::map<int, std::string> mapped;
    for (int i = 0; i < n; ++i) { int key; std::string value; std::cin >> key >> value; if (value == "_") value.clear(); mapped[key] = value; }
    try { std::string result = remap_imatrix(name, mapped); std::cout << "OK " << result << '\n'; }
    catch (const std::exception &) { std::cout << "ERROR\n"; }
  }
}
'''
        remap_cases_data, remap_seeds = remap_cases()
        remap_cpp = td / "remap.cpp"
        remap_exe = td / "remap"
        remap_cpp.write_text(remap_source)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        str(remap_cpp), "-o", str(remap_exe)], check=True)
        records = [str(len(remap_cases_data))]
        for name, mapping in remap_cases_data:
            fields = [name, str(len(mapping))]
            for key, value in mapping.items():
                fields.extend((str(key), value if value else "_"))
            records.append(" ".join(fields))
        expected = subprocess.run([str(remap_exe)], input="\n".join(records) + "\n",
                                  text=True, stdout=subprocess.PIPE,
                                  check=True).stdout.splitlines()
        for index, ((name, mapping), line) in enumerate(zip(remap_cases_data, expected)):
            mapping_form = "(" + " ".join(
                f"({key} . {json.dumps(value)})" for key, value in mapping.items()) + ")"
            if line == "ERROR":
                expected_form = "'error"
            else:
                expected_form = json.dumps(line[3:])
            forms.append(
                f"(let ((got (condition-case nil "
                f"(nl-llm-quantize-remap-imatrix-tensor-name {json.dumps(name)} '{mapping_form}) "
                "(error 'error)))) "
                f"(unless (equal got {expected_form}) "
                f"(error \"imatrix name remap case {index}: %S\" got)))")
        forms.append(
            "(unless (equal (nl-llm-quantize-remap-imatrix-tensor-name "
            "\"blk.1.attn_q.weight\" (make-hash-table :test 'eql)) "
            "\"blk.1.attn_q.weight\") (error \"empty imatrix map identity\"))")
        forms.append(
            "(let ((table (make-hash-table :test 'equal))) "
            "(puthash \"blk.2.attn_q.weight\" [1.0 2.0] table) "
            "(let* ((filtered (nl-llm-quantize-filter-imatrix-weights "
            "table '(:included-weights (\"blk.2\")))) "
            "(remapped (nl-llm-quantize--target-remap-side-data "
            "'(:tensors ((:name \"blk.1.attn_q.weight\"))) filtered '((2 . \"1\"))))) "
            "(unless (equal (gethash \"blk.1.attn_q.weight\" remapped) [1.0 2.0]) "
            "(error \"imatrix weight name remapping\"))))")
        forms.append(
            "(unless (equal "
            "(nl-llm-quantize-target-probe-scales "
            "(list (list :name \"blk.1.attn_q.weight\" :probe-name \"blk.7.attn_q.weight\" "
            ":probe-type 'q4_0 :candidates (list (list :type 'q4_0 :error 0.5)))) "
            "(list (list :tensor \"blk.7.attn_q.weight\" :type 'q4_0 :dkl 0.25)) nil) "
            "'(:scales ((\"blk.1.attn_q.weight\" . 0.5)) :unprobed nil "
            ":scores ((:tensor \"blk.1.attn_q.weight\" :type \"q4_0\" "
            ":dkl 0.25 :error 0.5 :scale 0.5)))) "
            "(error \"target probe name remapping\"))")
        chunk_source = r'''#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <ggml.h>
int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    const int64_t n0 = std::strtoll(argv[1], nullptr, 10);
    const int64_t n1 = std::strtoll(argv[2], nullptr, 10);
    const int64_t n2 = std::strtoll(argv[3], nullptr, 10);
    std::vector<float> input(n0*n1*n2), weights(n0*n2);
    std::vector<uint8_t> output((n0/32*18)*n1*n2);
    if (std::fread(input.data(), sizeof(float), input.size(), stdin) != input.size() ||
        std::fread(weights.data(), sizeof(float), weights.size(), stdin) != weights.size()) return 3;
    const size_t bytes_per_expert = (size_t)(n0/32*18*n1);
    for (int64_t expert = 0; expert < n2; ++expert) {
        const size_t bytes = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, input.data() + expert*n0*n1,
            output.data() + expert*bytes_per_expert, 0, n1, n0,
            weights.data() + expert*n0);
        if (bytes != bytes_per_expert) return 4;
    }
    return std::fwrite(output.data(), 1, output.size(), stdout) == output.size() ? 0 : 5;
}'''
        chunk_cpp = td / "target-chunk.cpp"
        chunk_exe = td / "target-chunk"
        chunk_cpp.write_text(chunk_source)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        "-I", str(Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) /
                                  "src/ggml/include"), str(chunk_cpp),
                        "-L", str(Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref")) /
                                  "build/bin"), "-lggml-base",
                        f"-Wl,-rpath,{Path(os.environ.get('LLAMA_REF', '/tmp/llama-ref')) / 'build/bin'}",
                        "-o", str(chunk_exe)], check=True)
        for case_index in (0, 5):
            _name, columns, rows, slices, _acts = cases[case_index]
            if case_index == 0:
                name = cases[case_index][0]
                quant_directory = "test-directory"
            else:
                name = "chunk.expert.weight"
                expert_model = td / "target-expert.gguf"
                fixture(expert_model, [(name, columns, rows, slices, False)])
                quant_directory = (
                    f"(nl-llm-quantize-read-gguf-directory "
                    f"{json.dumps(str(expert_model))})")
            raw_values = [value_for(0, slice_index, row, column)
                          for slice_index in range(slices)
                          for row in range(rows) for column in range(columns)]
            weights = [f32(0.25 + slice_index * 0.125 + column * 0.003)
                       for slice_index in range(slices)
                       for column in range(columns)]
            expected_path = td / f"target-chunk-{case_index}.reference"
            subprocess.run(
                [str(chunk_exe), str(columns), str(rows), str(slices)],
                input=struct.pack("<" + "f" * len(raw_values), *raw_values) +
                      struct.pack("<" + "f" * len(weights), *weights),
                stdout=expected_path.open("wb"), check=True)
            weight_form = "[" + " ".join(map(elisp_number, weights)) + "]"
            forms.append(
                f"(let* ((directory {quant_directory}) "
                f"(tensor (cl-find {json.dumps(name)} (plist-get directory :tensors) "
                ":key (lambda (item) (plist-get item :name)) :test #'equal)) "
                f"(weights {weight_form}) "
                f"(expected (with-temp-buffer (set-buffer-multibyte nil) "
                f"(insert-file-contents-literally {json.dumps(str(expected_path))}) (buffer-string))) "
                f"(got (nl-llm-quantize-convert-gguf-tensor directory tensor 'q4_0 weights))) "
                f"(unless (string= got expected) "
                "(let ((index 0)) "
                "(while (and (< index (min (length got) (length expected))) "
                "(= (aref got index) (aref expected index))) (setq index (1+ index))) "
                f"(error \"GGUF imatrix row/expert chunk case {case_index}: at %d got %d want %d, lengths %d/%d\" "
                "index (and (< index (length got)) (aref got index)) "
                "(and (< index (length expected)) (aref expected index)) "
                "(length got) (length expected)))))")
        main = td / "sample.el"
        main.write_text("\n".join(forms) + '\n(princ "GGUF TARGET SAMPLE PASS\\n")\n')
        for label, runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")), "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools")]),
        ):
            subprocess.run(runtime + ["-l", str(ROOT / "tools/quantize.el"), "-l", str(main)], check=True)
            print(f"{label} sampled GGUF tensor pass: {len(cases)} tensor shapes; "
                  f"imatrix remap pass: {len(remap_cases_data)} cases, seeds={remap_seeds}")


if __name__ == "__main__":
    main()
