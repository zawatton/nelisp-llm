#!/usr/bin/env python3
"""Compare modern GGUF imatrix loading with b13726 common_imatrix_load."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"


def u32(value):
    return struct.pack("<I", value)


def u64(value):
    return struct.pack("<Q", value)


def ggstr(value):
    data = value.encode()
    return u64(len(data)) + data


def kv_u32(key, value):
    return ggstr(key) + u32(4) + u32(value)


def kv_strings(key, values):
    return ggstr(key) + u32(9) + u32(8) + u64(len(values)) + b"".join(ggstr(x) for x in values)


def kv_array(key, element_type, values, pack):
    return ggstr(key) + u32(9) + u32(element_type) + u64(len(values)) + b"".join(pack(x) for x in values)


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def make_gguf(path, include_probes=True, drop_probe_key=None):
    values = {
        "blk.0.weight.in_sum2": [1.25, -2.0, 3.0, 4.0],
        "blk.0.weight.in_sum": [5.0, -6.0, 7.0, 8.0],
        "blk.0.weight.counts": [2.0, 1.0],
        "blk.0.weight.stats": [0.5, 0.25, 4.0],
    }
    metadata = [kv_u32("general.alignment", 32),
                kv_u32("imatrix.chunk_count", 3),
                kv_u32("imatrix.chunk_size", 64),
                kv_strings("imatrix.datasets", ["sample-a", "sample-b"])]
    if include_probes:
        metadata += [kv_array("imatrix.probe.tensors", 8, ["blk.0.weight", "blk.1.weight"], ggstr),
                     kv_array("imatrix.probe.types", 8, ["Q4_0", "Q8_0"], ggstr),
                     kv_array("imatrix.probe.dkl", 12, [0.125, 0.25], lambda x: struct.pack("<d", x)),
                     kv_array("imatrix.probe.dkl_se", 12, [0.01, 0.02], lambda x: struct.pack("<d", x)),
                     kv_array("imatrix.probe.tokens", 4, [100, 200], u32),
                     kv_u32("imatrix.probe.chunk_size", 128),
                     kv_u32("imatrix.probe.chunk_count", 7),
                     ggstr("imatrix.probe.dataset") + u32(8) + ggstr("probe-set")]
    if drop_probe_key is not None:
        metadata = [item for item in metadata if not item.startswith(ggstr(drop_probe_key))]
    metadata = b"".join(metadata)
    # Tensor information length is independent of its offset values.
    info_size = sum(len(ggstr(name)) + 4 + 8 + 4 + 8 for name in values)
    header_size = 24 + len(metadata) + info_size
    data_start = align(header_size, 32)
    offsets = {}
    cursor = 0
    payloads = []
    for name, row in values.items():
        cursor = align(cursor, 32)
        offsets[name] = cursor
        data = struct.pack("<" + "f" * len(row), *row)
        payloads.append((cursor, data))
        cursor += len(data)
    tensors = bytearray()
    for name, row in values.items():
        tensors += ggstr(name) + u32(1) + u64(len(row)) + u32(0) + u64(offsets[name])
    blob = bytearray(b"GGUF" + u32(3) + u64(len(values)) + u64(12 if include_probes else 4) + metadata + tensors)
    blob += bytes(data_start - len(blob))
    for offset, data in payloads:
        blob += bytes(data_start + offset - len(blob))
        blob += data
    blob += bytes(align(len(blob), 32) - len(blob))
    path.write_bytes(blob)


source = r'''#include "imatrix-loader.h"
#include <cstdint>
#include <cstring>
#include <iostream>
static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
int main(int argc, char ** argv) {
    common_imatrix m;
    if (!common_imatrix_load(argv[1], m)) return 2;
    const auto & e = m.entries.at("blk.0.weight");
    std::cout << m.chunk_count << "\t" << m.chunk_size << "\t" << m.has_metadata
              << "\t" << m.datasets.size();
    for (const auto & d : m.datasets) std::cout << "\t" << d;
    std::cout << "\t" << m.probes.size();
    for (const auto & p : m.probes) std::cout << "\t" << p.tensor << "\t" << p.type << "\t" << p.dkl << "\t" << p.dkl_se << "\t" << p.tokens;
    std::cout << "\t" << m.probe_chunk_size << "\t" << m.probe_chunk_count << "\t" << m.probe_dataset;
    std::cout << "\t" << m.stats_schema.size();
    for (const auto & v : m.stats_schema) std::cout << "\t" << v;
    std::cout << "\t" << e.counts.size();
    for (auto v : e.counts) std::cout << "\t" << v;
    std::cout << "\t" << e.sums.size();
    for (auto v : e.sums) std::cout << "\t" << bits(v);
    std::cout << "\t" << e.activations.size();
    for (auto v : e.activations) std::cout << "\t" << bits(v);
    std::cout << "\t" << e.stats.size();
    for (auto v : e.stats) std::cout << "\t" << bits(v);
    std::cout << "\n";
}
'''

with tempfile.TemporaryDirectory(prefix="nl-imatrix-gguf-") as directory:
    temp = Path(directory)
    gguf = temp / "imatrix.gguf"
    make_gguf(gguf)
    gguf_no_probes = temp / "imatrix-no-probes.gguf"
    make_gguf(gguf_no_probes, include_probes=False)
    gguf_partial_probes = temp / "imatrix-partial-probes.gguf"
    make_gguf(gguf_partial_probes, drop_probe_key="imatrix.probe.types")
    cpp = temp / "imatrix-ref.cpp"
    helper = temp / "imatrix-ref"
    cpp.write_text(source)
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O2", "-I", str(LLAMA / "src/common"),
        "-I", str(LLAMA / "src/ggml/include"), str(cpp),
        str(LIB / "libllama-common.so.1.2.0"), f"-Wl,-rpath,{LIB}", "-o", str(helper),
    ], check=True)
    fields = subprocess.run([str(helper), str(gguf)], text=True,
                            stdout=subprocess.PIPE, check=True).stdout.rstrip("\n").split("\t")
    fields_no_probes = subprocess.run([str(helper), str(gguf_no_probes)], text=True,
                                      stdout=subprocess.PIPE, check=True).stdout.rstrip("\n").split("\t")
    partial_probe_result = subprocess.run([str(helper), str(gguf_partial_probes)],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if partial_probe_result.returncode != 2:
        raise AssertionError("b13726 accepted incomplete imatrix probe arrays")
    pos = 0
    chunk_count, chunk_size, has_metadata, ndatasets = map(int, fields[:4])
    pos = 4
    datasets = fields[pos:pos + ndatasets]
    pos += ndatasets
    nprobes = int(fields[pos]); pos += 1
    probes = []
    for _ in range(nprobes):
        probes.append((fields[pos], fields[pos + 1], float(fields[pos + 2]),
                       float(fields[pos + 3]), int(fields[pos + 4])))
        pos += 5
    probe_chunk_size, probe_chunk_count = map(int, fields[pos:pos + 2])
    probe_dataset = fields[pos + 2]
    pos += 3
    no_probe_probe_pos = 4 + int(fields_no_probes[3])
    no_probe_n = int(fields_no_probes[no_probe_probe_pos])
    no_probe_pos = no_probe_probe_pos + 1 + no_probe_n * 5
    no_probe_scalars = list(map(int, fields_no_probes[no_probe_pos:no_probe_pos + 2]))
    no_probe_dataset = fields_no_probes[no_probe_pos + 2]
    nschema = int(fields[pos]); pos += 1
    schema = fields[pos:pos + nschema]; pos += nschema
    ncounts = int(fields[pos]); pos += 1
    counts = list(map(int, fields[pos:pos + ncounts])); pos += ncounts
    vectors = []
    for _ in range(3):
        n = int(fields[pos]); pos += 1
        vectors.append(list(map(int, fields[pos:pos + n]))); pos += n
    sums, activations, stats = vectors
    normalized_weight_bits = []
    row_width = len(sums) // len(counts)
    for index, sum_bits in enumerate(sums):
        value = struct.unpack("<f", struct.pack("<I", sum_bits))[0]
        weight = struct.unpack("<f", struct.pack("<f", value / counts[index // row_width]))[0]
        normalized_weight_bits.append(struct.unpack("<I", struct.pack("<f", weight))[0])

    def lisp_list(values):
        items = [json.dumps(value) if isinstance(value, str) else str(value)
                 for value in values]
        return "'(" + " ".join(items) + ")"

    probe_forms = "'(" + " ".join(
        "(:tensor %s :type %s :dkl %s :dkl-se %s :tokens %d)" %
        (json.dumps(tensor), json.dumps(kind), repr(dkl), repr(dkl_se), tokens)
        for tensor, kind, dkl, dkl_se, tokens in probes) + ")"

    form = f'''(let ((matrix (nl-llm-quantize-read-imatrix-gguf {json.dumps(str(gguf))})))
  (let* ((entry (cdr (assoc "blk.0.weight" (plist-get matrix :entries))))
         (bits (lambda (v) (mapcar #'nl-llm-ggml--float-to-f32-bits (append v nil)))))
    (unless (and (= (plist-get matrix :chunk-count) {chunk_count})
                 (= (plist-get matrix :chunk-size) {chunk_size})
                 (eq (not (null (plist-get matrix :has-metadata))) {'t' if has_metadata else 'nil'})
                 (equal (plist-get matrix :datasets) {lisp_list(datasets)})
                 (equal (plist-get matrix :probes) {probe_forms})
                 (= (plist-get matrix :probe-chunk-size) {probe_chunk_size})
                 (= (plist-get matrix :probe-chunk-count) {probe_chunk_count})
                 (equal (plist-get matrix :probe-dataset) {json.dumps(probe_dataset)})
                 (equal (plist-get matrix :stats-schema) {lisp_list(schema)})
                 (equal (append (plist-get entry :counts) nil) {lisp_list(counts)})
                 (equal (funcall bits (plist-get entry :sums)) {lisp_list(sums)})
                 (equal (funcall bits (plist-get entry :activations)) {lisp_list(activations)})
                 (equal (funcall bits (plist-get entry :stats)) {lisp_list(stats)}))
      (error "GGUF imatrix reference mismatch: %S" matrix))))
(let* ((loaded (nl-llm-quantize-read-imatrix-file {json.dumps(str(gguf))}))
       (table (nl-llm-quantize-imatrix-weight-table loaded))
       (weights (gethash "blk.0.weight" table)))
  (unless (and (eq (plist-get loaded :format) 'gguf)
               (equal (mapcar #'nl-llm-ggml--float-to-f32-bits (append weights nil))
                      {lisp_list(normalized_weight_bits)}))
    (error "GGUF imatrix weight-table mismatch: %S" weights)))
(princ "IMATRIX GGUF PASS entries=1 tensors=4 metadata=12 probes=2\\n")
'''
    script = temp / "check.el"
    no_probe_form = f'''(let ((matrix (nl-llm-quantize-read-imatrix-gguf {json.dumps(str(gguf_no_probes))})))
  (unless (and (null (plist-get matrix :probes))
               (= (plist-get matrix :probe-chunk-size) {no_probe_scalars[0]})
               (= (plist-get matrix :probe-chunk-count) {no_probe_scalars[1]})
               (equal (plist-get matrix :probe-dataset) {json.dumps(no_probe_dataset)}))
    (error "GGUF empty-probe reference mismatch: %S" matrix)))
(princ "IMATRIX GGUF NO-PROBES PASS\\n")
'''
    partial_probe_form = f'''(unless (condition-case nil
                         (progn (nl-llm-quantize-read-imatrix-gguf {json.dumps(str(gguf_partial_probes))}) nil)
                       (error t))
  (error "GGUF reader accepted incomplete probe arrays"))
(princ "IMATRIX GGUF PARTIAL-PROBES REJECTED\\n")
'''
    script.write_text(";;; -*- lexical-binding: t; -*-\n(require 'nl-llm-quantize)\n" + form + no_probe_form + partial_probe_form)
    for runtime in (
        [os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp"),
         "-L", str(ROOT / "tools"), "-l", str(ROOT / "tools" / "quantize.el")],
        [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
         "-Q", "--batch", "-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
         "-l", str(ROOT / "tools" / "quantize.el")],
    ):
        subprocess.run(runtime + ["-l", str(script)], check=True)
