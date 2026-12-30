#!/usr/bin/env python3
"""Compare the Lisp GGUF directory reader with b13726's gguf API."""
import os
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))
LIB = LLAMA / "build/bin"
REFERENCE_BUILD_INFO = subprocess.run(
    [str(LIB / "llama-cli"), "--version"], check=True, text=True,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    env=os.environ.copy()).stdout


def u32(n):
    return int(n).to_bytes(4, "little")


def u64(n):
    return int(n).to_bytes(8, "little")


def string(text):
    data = text.encode("utf-8")
    return u64(len(data)) + data


def metadata(name, kind, value):
    return string(name) + u32(kind) + value


def array(kind, values):
    return u32(kind) + u64(len(values)) + b"".join(values)


def make_fixture(path, version, tensors_enabled):
    kvs = b"".join([
        metadata("general.alignment", 4, u32(64)),
        metadata("general.name", 8, string("directory café ☃")),
        metadata("quant.test.enabled", 7, b"\x01"),
        metadata("quant.test.scales", 9, array(6, [
            struct.pack("<f", 1.25), struct.pack("<f", 2.5),
            struct.pack("<f", 5.0),
        ])),
    ])
    tensor_defs = ([
        ("blk.0.attn_q.weight", [32, 2], 0, 0, 256),
        ("blk.0.ffn_down.weight", [32, 2], 2, 256, 36),
        ("blk.1.attn_v.weight", [256], 17, 320, 74),
    ] if tensors_enabled else [])
    table = b""
    for name, dims, type_id, tensor_offset, _payload_size in tensor_defs:
        table += string(name) + u32(len(dims))
        table += b"".join(u64(dim) for dim in dims)
        table += u32(type_id) + u64(tensor_offset)
    header = b"GGUF" + u32(version) + u64(len(tensor_defs)) + u64(4) + kvs + table
    data_start = ((len(header) + 63) // 64 * 64) if tensor_defs else 0
    payload_end = max((offset + size for _, _, _, offset, size in tensor_defs),
                      default=0)
    payload = bytearray(payload_end)
    for name, _dims, type_id, offset, size in tensor_defs:
        for i in range(size):
            payload[offset + i] = (type_id * 19 + len(name) + i * 7) & 255
        if name == "blk.0.attn_q.weight":
            values = [(i % 11 - 5) / 3.0 for i in range(64)]
            payload[offset:offset + size] = struct.pack("<64f", *values)
    path.write_bytes(header + b"\x00" * (data_start - len(header)) + payload)


def make_type_fixture(path, type_rows):
    kvs = b"".join([
        metadata("general.alignment", 4, u32(64)),
        metadata("general.name", 8, string("directory café ☃")),
        metadata("quant.test.enabled", 7, b"\x01"),
        metadata("quant.test.scales", 9, array(6, [
            struct.pack("<f", 1.25), struct.pack("<f", 2.5),
            struct.pack("<f", 5.0),
        ])),
    ])
    tensor_defs = []
    offset = 0
    for type_id, name, block, block_bytes in type_rows:
        offset = (offset + 63) // 64 * 64
        tensor_defs.append((f"type.{name}", [block, 1], type_id, offset, block_bytes))
        offset += block_bytes
    table = b""
    for name, dims, type_id, tensor_offset, _payload_size in tensor_defs:
        table += string(name) + u32(len(dims))
        table += b"".join(u64(dim) for dim in dims)
        table += u32(type_id) + u64(tensor_offset)
    header = b"GGUF" + u32(3) + u64(len(tensor_defs)) + u64(4) + kvs + table
    data_start = (len(header) + 63) // 64 * 64
    payload_end = max((tensor_offset + size
                       for _, _, _, tensor_offset, size in tensor_defs), default=0)
    payload = bytearray(payload_end)
    for name, _dims, type_id, offset, size in tensor_defs:
        for i in range(size):
            payload[offset + i] = (type_id * 19 + len(name) + i * 7) & 255
    path.write_bytes(header + b"\x00" * (data_start - len(header)) + payload)


def make_many_fixture(path, count):
    kvs = b"".join([
        metadata("general.alignment", 4, u32(64)),
        metadata("general.name", 8, string("directory café ☃")),
        metadata("quant.test.enabled", 7, b"\x01"),
        metadata("quant.test.scales", 9, array(6, [
            struct.pack("<f", 1.25), struct.pack("<f", 2.5),
            struct.pack("<f", 5.0),
        ])),
    ])
    tensor_defs = [(f"wide.tensor.{i:04d}", [1], 0, 64 * i, 4)
                   for i in range(count)]
    table = b"".join(string(name) + u32(1) + u64(1) + u32(0) + u64(offset)
                     for name, _dims, _type, offset, _size in tensor_defs)
    header = b"GGUF" + u32(3) + u64(count) + u64(4) + kvs + table
    data_start = (len(header) + 63) // 64 * 64
    payload_end = max(offset + size for _, _, _, offset, size in tensor_defs)
    payload = bytearray(payload_end)
    for name, _dims, type_id, offset, size in tensor_defs:
        for i in range(size):
            payload[offset + i] = (type_id * 19 + len(name) + i * 7) & 255
    path.write_bytes(header + b"\x00" * (data_start - len(header)) + payload)


def make_imatrix_fixture(path, tensor_name, weights):
    kv_entries = [
        metadata("general.alignment", 4, u32(32)),
        metadata("imatrix.chunk_count", 4, u32(1)),
        metadata("imatrix.chunk_size", 4, u32(64)),
        metadata("imatrix.datasets", 9, array(8, [string("calibration-set")])),
    ]
    kvs = b"".join(kv_entries)
    definitions = [(tensor_name + ".in_sum2", weights, 0),
                   (tensor_name + ".counts", [1.0], len(weights) * 4)]
    table = b""
    payload = bytearray()
    for name, values, offset in definitions:
        table += string(name) + u32(1) + u64(len(values)) + u32(0) + u64(offset)
        data = struct.pack("<" + "f" * len(values), *values)
        if len(payload) < offset:
            payload += bytes(offset - len(payload))
        payload += data
    header = b"GGUF" + u32(3) + u64(len(definitions)) + u64(len(kv_entries)) + kvs + table
    data_start = (len(header) + 31) // 32 * 32
    path.write_bytes(header + bytes(data_start - len(header)) + payload)


with tempfile.TemporaryDirectory(prefix="nl-gguf-directory-") as directory:
    directory = Path(directory)
    fixtures = [
        ("v3-full", directory / "v3-full.gguf", 3, True),
        ("v2-full", directory / "v2-full.gguf", 2, True),
        ("v3-empty", directory / "v3-empty.gguf", 3, False),
    ]
    for _label, path, version, tensors_enabled in fixtures:
        make_fixture(path, version, tensors_enabled)
    type_adapter = directory / "ggml-types"
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"),
                    str(ROOT / "test/quant-reference.c"), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(type_adapter)],
                   check=True)
    type_rows = []
    for row in subprocess.run([str(type_adapter), "--types"], check=True, text=True,
                              stdout=subprocess.PIPE).stdout.splitlines():
        type_id, name, block, block_bytes = row.split("\t")
        type_rows.append((int(type_id), name, int(block), int(block_bytes)))
    type_fixture = directory / "all-types.gguf"
    make_type_fixture(type_fixture, type_rows)
    fixtures.append((f"all-{len(type_rows)}-types", type_fixture, 3, True))
    wide_fixture = directory / "wide-directory.gguf"
    make_many_fixture(wide_fixture, 220)
    fixtures.append(("wide-directory-220", wide_fixture, 3, True))
    ref_c = directory / "gguf-directory-ref.c"
    ref_bin = directory / "gguf-directory-ref"
    lisp = directory / "gguf-directory-test.el"

    ref_c.write_text(r'''#include <inttypes.h>
#include <stdio.h>
#include <gguf.h>
int main(int argc, char **argv) {
    struct gguf_init_params params = { true, NULL };
    struct gguf_context *ctx = gguf_init_from_file(argv[1], params);
    FILE *payload = fopen(argv[1], "rb");
    if (!ctx) return 2;
    if (!payload) return 3;
    printf("H %u %zu %" PRId64 " %" PRId64 " %zu\n",
        gguf_get_version(ctx), gguf_get_alignment(ctx), gguf_get_n_kv(ctx),
        gguf_get_n_tensors(ctx), gguf_get_data_offset(ctx));
    for (int64_t i = 0; i < gguf_get_n_kv(ctx); ++i)
        printf("M %s %d\n", gguf_get_key(ctx, i), gguf_get_kv_type(ctx, i));
    int64_t name_id = gguf_find_key(ctx, "general.name");
    if (name_id >= 0) printf("V general.name %s\n", gguf_get_val_str(ctx, name_id));
    int64_t file_type_id = gguf_find_key(ctx, "general.file_type");
    if (file_type_id >= 0)
        printf("V general.file_type %u\n", gguf_get_val_u32(ctx, file_type_id));
    int64_t imatrix_file_id = gguf_find_key(ctx, "quantize.imatrix.file");
    if (imatrix_file_id >= 0)
        printf("V quantize.imatrix.file %s\n", gguf_get_val_str(ctx, imatrix_file_id));
    int64_t imatrix_dataset_id = gguf_find_key(ctx, "quantize.imatrix.dataset");
    if (imatrix_dataset_id >= 0)
        printf("V quantize.imatrix.dataset %s\n", gguf_get_val_str(ctx, imatrix_dataset_id));
    int64_t imatrix_entries_id = gguf_find_key(ctx, "quantize.imatrix.entries_count");
    if (imatrix_entries_id >= 0)
        printf("V quantize.imatrix.entries_count %u\n", gguf_get_val_u32(ctx, imatrix_entries_id));
    int64_t imatrix_chunks_id = gguf_find_key(ctx, "quantize.imatrix.chunks_count");
    if (imatrix_chunks_id >= 0)
        printf("V quantize.imatrix.chunks_count %u\n", gguf_get_val_u32(ctx, imatrix_chunks_id));
    int64_t extra_f32_id = gguf_find_key(ctx, "quant.test.extra_f32");
    if (extra_f32_id >= 0)
        printf("V quant.test.extra_f32 %.9g\n", gguf_get_val_f32(ctx, extra_f32_id));
    int64_t extra_f64_id = gguf_find_key(ctx, "quant.test.extra_f64");
    if (extra_f64_id >= 0)
        printf("V quant.test.extra_f64 %.17g\n", gguf_get_val_f64(ctx, extra_f64_id));
    int64_t extra_array_id = gguf_find_key(ctx, "quant.test.extra_strings");
    if (extra_array_id >= 0)
        printf("V quant.test.extra_strings %s %s\n",
               gguf_get_arr_str(ctx, extra_array_id, 0),
               gguf_get_arr_str(ctx, extra_array_id, 1));
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
        const int64_t *ne = gguf_get_tensor_ne(ctx, i);
        printf("T %s %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64
               " %d %zu %zu\n", gguf_get_tensor_name(ctx, i),
            ne[0], ne[1], ne[2], ne[3], gguf_get_tensor_type(ctx, i),
            gguf_get_tensor_offset(ctx, i), gguf_get_tensor_size(ctx, i));
        size_t size = gguf_get_tensor_size(ctx, i);
        if (fseek(payload, (long)(gguf_get_data_offset(ctx) +
                                  gguf_get_tensor_offset(ctx, i)), SEEK_SET) != 0)
            return 4;
        printf("B %s ", gguf_get_tensor_name(ctx, i));
        for (size_t j = 0; j < size; ++j) {
            int value = fgetc(payload);
            if (value == EOF) return 5;
            printf("%02x", value);
        }
        printf("\n");
    }
    fclose(payload);
    gguf_free(ctx);
    return 0;
}
''')
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-I",
                    str(LLAMA / "src/ggml/include"), str(ref_c), "-L", str(LIB),
                    "-lggml-base", f"-Wl,-rpath,{LIB}", "-o", str(ref_bin)],
                   check=True)
    for label, model, _version, _tensors_enabled in fixtures:
      output = directory / f"{label}.copy.gguf"
      expected = subprocess.run([str(ref_bin), str(model)], check=True, text=True,
                                stdout=subprocess.PIPE).stdout
      lisp.write_text(f''';;; -*- lexical-binding: t; -*-
(require 'nl-llm-quantize-options)
(let* ((directory (nl-llm-quantize-read-gguf-directory {json.dumps(str(model))}))
       (output {json.dumps(str(output))})
       (metadata (plist-get directory :metadata))
       (scale-entry (assoc "quant.test.scales" metadata))
       (scale-array (plist-get (cdr scale-entry) :value)))
  (unless (= (plist-get directory :alignment) 64)
    (error "alignment mismatch"))
  (unless (equal (nl-llm-quantize--gguf-get metadata "general.name")
                 "directory café ☃")
    (error "string metadata mismatch"))
  (unless (eq (nl-llm-quantize--gguf-get metadata "quant.test.enabled") t)
    (error "bool metadata mismatch"))
  (unless (equal (plist-get scale-array :items) '(1.25 2.5 5.0))
    (error "array metadata mismatch: %S" scale-array))
  (princ (format "H %d %d %d %d %d\\n"
                 (plist-get directory :version) (plist-get directory :alignment)
                 (length metadata) (length (plist-get directory :tensors))
                 (plist-get directory :data-start)))
  (dolist (entry metadata)
    (princ (format "M %s %d\\n" (car entry) (plist-get (cdr entry) :type))))
  (princ (format "V general.name %s\\n"
                 (nl-llm-quantize--gguf-get metadata "general.name")))
  (dolist (tensor (plist-get directory :tensors))
    (let* ((dims (append (plist-get tensor :dimensions) '(1 1 1 1)))
           (size (plist-get tensor :byte-size))
           (split (/ size 2))
           (bytes (concat
                   (nl-llm-quantize-read-gguf-tensor-range directory tensor 0 split)
                   (nl-llm-quantize-read-gguf-tensor-range
                    directory tensor split (- size split)))))
      (princ (format "T %s %d %d %d %d %d %d %d\\n"
                     (plist-get tensor :name) (nth 0 dims) (nth 1 dims)
                     (nth 2 dims) (nth 3 dims) (plist-get tensor :type-id)
                     (plist-get tensor :offset) size))
      (princ (format "B %s %s\\n" (plist-get tensor :name)
                     (mapconcat (lambda (byte) (format "%02x" byte))
                                (append bytes nil) "")))))
  (let ((tensor (car (plist-get directory :tensors))))
    (when tensor
      (unless (equal (nl-llm-quantize-read-gguf-tensor-range
                      directory tensor (plist-get tensor :byte-size) 0) "")
        (error "empty range mismatch"))
      (unless (condition-case nil
                  (progn (nl-llm-quantize-read-gguf-tensor-range
                          directory tensor -1 1) nil)
                (error t))
        (error "negative tensor range accepted"))
      (unless (condition-case nil
                  (progn (nl-llm-quantize-read-gguf-tensor-range
                          directory tensor 0 (1+ (plist-get tensor :byte-size))) nil)
                (error t))
        (error "oversized tensor range accepted"))))
  (nl-llm-quantize-write-gguf directory output nil))
''')
      for runtime_label, runtime in (
          ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
          ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                      "-Q", "--batch"]),
      ):
        actual = subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L",
                                           str(ROOT / "tools"), "-l",
                                           str(ROOT / "tools/quantize.el"), "-l",
                                           str(lisp)], check=True, text=True,
                                stdout=subprocess.PIPE).stdout
        if actual != expected:
            raise SystemExit(f"{runtime_label} {label} GGUF directory mismatch\n"
                             f"expected:\n{expected}actual:\n{actual}")
        written = subprocess.run([str(ref_bin), str(output)], check=True, text=True,
                                 stdout=subprocess.PIPE).stdout
        if written != expected:
            raise SystemExit(f"{runtime_label} {label} GGUF copy mismatch\n"
                             f"expected:\n{expected}written:\n{written}")
        print(f"{runtime_label} {label} GGUF directory PASS metadata=4")
      if label == "v3-full":
        input_floats = directory / "replace-input.f32"
        expected_quant = directory / "replace-q4_0.reference"
        weights_path = directory / "replace-weights.f32"
        expected_weighted = directory / "replace-q4_0-weighted.reference"
        values = [(i % 11 - 5) / 3.0 for i in range(64)]
        input_floats.write_bytes(struct.pack("<64f", *values))
        with input_floats.open("rb") as source, expected_quant.open("wb") as target:
            subprocess.run([str(type_adapter), "--encode", "2", "64"],
                           stdin=source, stdout=target, check=True)
        weights = [0.5 + (i % 7) * 0.25 for i in range(32)]
        weights_raw = struct.pack("<32f", *weights)
        weights_path.write_bytes(weights_raw)
        weights_imatrix = directory / "weights.imatrix.gguf"
        make_imatrix_fixture(weights_imatrix, "blk.0.attn_q.weight", weights)
        chunk_source = r'''#include <cstdint>
#include <cstdio>
#include <ggml.h>
int main() {
    float values[64];
    float weights[32];
    uint8_t output[36];
    if (std::fread(values, sizeof(float), 64, stdin) != 64 ||
        std::fread(weights, sizeof(float), 32, stdin) != 32) return 2;
    const size_t size = ggml_quantize_chunk(GGML_TYPE_Q4_0, values, output,
                                             0, 2, 32, weights);
    return std::fwrite(output, 1, size, stdout) == size ? 0 : 3;
}'''
        chunk_cpp = directory / "quantize-chunk.cpp"
        chunk_ref = directory / "quantize-chunk"
        chunk_cpp.write_text(chunk_source)
        subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-I",
                        str(LLAMA / "src/ggml/include"), str(chunk_cpp),
                        "-L", str(LIB), "-lggml-base", f"-Wl,-rpath,{LIB}",
                        "-o", str(chunk_ref)], check=True)
        with expected_weighted.open("wb") as target:
            subprocess.run([str(chunk_ref)],
                           input=input_floats.read_bytes() + weights_raw,
                           stdout=target, check=True)
        for replacement_runtime_label, replacement_runtime in (
            ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
            ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                        "-Q", "--batch"]),
        ):
          replacement_output = directory / f"{replacement_runtime_label}.replacement.gguf"
          weighted_output = directory / f"{replacement_runtime_label}.weighted.gguf"
          filtered_output = directory / f"{replacement_runtime_label}.filtered.gguf"
          planned_output = directory / f"{replacement_runtime_label}.planned.gguf"
          cli_output = directory / f"{replacement_runtime_label}.cli.gguf"
          streamed_cli_output = directory / f"{replacement_runtime_label}.streamed-cli.gguf"
          kept_split_prefix = directory / f"{replacement_runtime_label}.kept-split.gguf"
          kept_split_output = directory / f"{replacement_runtime_label}.kept-split-00001-of-00001.gguf"
          split_input_prefix = directory / f"{replacement_runtime_label}.split-input"
          split_input_0 = directory / f"{replacement_runtime_label}.split-input-00001-of-00002.gguf"
          split_input_1 = directory / f"{replacement_runtime_label}.split-input-00002-of-00002.gguf"
          split_output_prefix = directory / f"{replacement_runtime_label}.split-output.gguf"
          split_output_0 = directory / f"{replacement_runtime_label}.split-output-00001-of-00002.gguf"
          split_output_1 = directory / f"{replacement_runtime_label}.split-output-00002-of-00002.gguf"
          pruned_output = directory / f"{replacement_runtime_label}.pruned.gguf"
          requantized_input = directory / f"{replacement_runtime_label}.requantized-input.gguf"
          requantized_output = directory / f"{replacement_runtime_label}.requantized-output.gguf"
          replacement_script = directory / "replace-tensor.el"
          slab_one_output = directory / f"{replacement_runtime_label}.slab-one.gguf"
          slab_two_output = directory / f"{replacement_runtime_label}.slab-two.gguf"
          replacement_script.write_text(f''';;; -*- lexical-binding: t; -*-
(require 'nl-llm-quantize-options)
(defun quant-test-read-bytes (file)
  (with-temp-buffer
    (set-buffer-multibyte nil)
    (insert-file-contents-literally file)
    (buffer-string)))
(let* ((directory (nl-llm-quantize-read-gguf-directory {json.dumps(str(model))}))
       (tensor (car (plist-get directory :tensors)))
       (bytes (nl-llm-quantize-convert-gguf-tensor directory tensor 'q4_0))
       (bytes-thread-one
        (nl-llm-quantize-convert-gguf-tensor directory tensor 'q4_0 nil 1))
       (bytes-thread-two
        (nl-llm-quantize-convert-gguf-tensor directory tensor 'q4_0 nil 2))
       (slab-one
        (progn
          (nl-llm-quantize-convert-gguf-tensor-to-file
           directory tensor 'q4_0 {json.dumps(str(slab_one_output))} nil 146 1)
          (quant-test-read-bytes {json.dumps(str(slab_one_output))})) )
       (slab-two
        (progn
          (nl-llm-quantize-convert-gguf-tensor-to-file
           directory tensor 'q4_0 {json.dumps(str(slab_two_output))} nil 292 2)
          (quant-test-read-bytes {json.dumps(str(slab_two_output))})) )
       (expected (with-temp-buffer (set-buffer-multibyte nil)
                   (insert-file-contents-literally {json.dumps(str(expected_quant))})
                   (buffer-string)))
       (weights-raw (with-temp-buffer (set-buffer-multibyte nil)
                      (insert-file-contents-literally {json.dumps(str(weights_path))})
                      (buffer-string)))
       (weights (nl-llm-ggml-decode 'f32 weights-raw 32)))
  (unless (string= (nl-llm-quantize-build-info)
                   {json.dumps(REFERENCE_BUILD_INFO)})
    (error "Pinned b13726 build information mismatch"))
  (unless (and (string= bytes expected)
               (string= bytes-thread-one expected)
               (string= bytes-thread-two expected))
    (error "GGUF writer fixture encoder mismatch"))
  (unless (and (string= slab-one expected) (string= slab-two expected)
               (= (nl-llm-quantize--gguf-rows-per-slab 2 145 146) 1)
               (= (nl-llm-quantize--gguf-rows-per-slab 2 146 146) 1)
               (= (nl-llm-quantize--gguf-rows-per-slab 2 292 146) 2))
    (error "GGUF row slab conversion mismatch"))
  (let ((result (nl-llm-quantize-write-gguf
                 directory {json.dumps(str(replacement_output))}
                 (list (cons (plist-get tensor :name)
                             (list :type 'q4_0 :bytes bytes)))
                 (list (cons "general.file_type" (list :type 4 :value 2))
                       (cons "general.alignment" (list :type 4 :value 128))
                       (cons "quant.test.extra_f32" (list :type 6 :value 1.25))
                       (cons "quant.test.extra_f64" (list :type 12 :value 2.5))
                       (cons "quant.test.extra_strings"
                             (list :type 9 :value
                                   (list :array-type 8 :items '("alpha" "βeta"))))))))
    (let ((first (car (plist-get result :tensors))))
      (unless (and (eq (plist-get first :type) 'q4_0)
                   (= (plist-get first :byte-size) (length expected))
                   (= (plist-get result :alignment) 128)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get result :metadata) "general.file_type") 2)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get result :metadata) "quant.test.extra_f32") 1.25)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get result :metadata) "quant.test.extra_f64") 2.5)
                   (equal (plist-get
                           (nl-llm-quantize--gguf-get
                            (plist-get result :metadata) "quant.test.extra_strings")
                           :items)
                          '("alpha" "βeta")))
        (error "GGUF replacement directory mismatch")))
    (unless (condition-case nil
                (progn (nl-llm-quantize-write-gguf
                        directory {json.dumps(str(replacement_output))}
                        (list (cons "not.a.tensor" (list :type 'q4_0 :bytes bytes))))
                       nil)
              (error t))
      (error "GGUF writer accepted unknown replacement name"))
    (unless (condition-case nil
                (progn (nl-llm-quantize-write-gguf
                        directory {json.dumps(str(replacement_output))}
                        (list (cons (plist-get tensor :name)
                                    (list :type 'q4_0 :bytes (substring bytes 1)))))
                       nil)
              (error t))
      (error "GGUF writer accepted malformed replacement size")))
  (let* ((weighted (nl-llm-quantize-convert-gguf-tensor
                    directory tensor 'q4_0 weights))
         (expected-weighted (with-temp-buffer (set-buffer-multibyte nil)
                              (insert-file-contents-literally
                               {json.dumps(str(expected_weighted))})
                              (buffer-string))))
    (unless (string= weighted expected-weighted)
      (error "GGUF weighted tensor conversion mismatch"))
    (let* ((architecture-input {json.dumps(str(directory / "architecture.gguf"))})
           (architecture-directory
            (nl-llm-quantize-write-gguf
             directory architecture-input nil
             (list (cons "general.architecture"
                         (list :type 8 :value "llama"))
                   (cons "split.no" (list :type 4 :value 0))
                   (cons "split.count" (list :type 4 :value 1))
                   (cons "split.tensors.count" (list :type 4 :value 3)))))
           (architecture-tensors (plist-get architecture-directory :tensors))
           (split-zero-directory
            (plist-put (copy-sequence architecture-directory) :tensors
                       (list (car architecture-tensors))))
           (split-one-directory
            (plist-put (copy-sequence architecture-directory) :tensors
                       (cdr architecture-tensors)))
           (split-zero
            (nl-llm-quantize-write-gguf
             split-zero-directory {json.dumps(str(split_input_0))} nil
             (list (cons "split.no" (list :type 2 :value 0))
                   (cons "split.count" (list :type 2 :value 2))
                   (cons "split.tensors.count" (list :type 5 :value 3)))))
           (split-one
            (nl-llm-quantize-write-gguf
             split-one-directory {json.dumps(str(split_input_1))} nil
             (list (cons "split.no" (list :type 2 :value 1))
                   (cons "split.count" (list :type 2 :value 2))
                   (cons "split.tensors.count" (list :type 5 :value 3)))))
           (merged-split
            (nl-llm-quantize-read-gguf-model {json.dumps(str(split_input_0))}))
           (merged-split-second
            (nl-llm-quantize-read-gguf-model {json.dumps(str(split_input_1))}))
           (split-quantized
            (nl-llm-quantize-gguf-file
             {json.dumps(str(split_input_0))} {json.dumps(str(split_output_prefix))} "F16"
             nil (list :allow-requantize t :keep-split t)))
           (split-output-0 (nl-llm-quantize-read-gguf-directory
                            {json.dumps(str(split_output_0))}))
           (split-output-1 (nl-llm-quantize-read-gguf-directory
                            {json.dumps(str(split_output_1))}))
           (quantized
            (nl-llm-quantize-convert-gguf-file
             architecture-directory {json.dumps(str(weighted_output))} "Q4_0"
             nil nil {json.dumps(str(weights_imatrix))}))
           (filtered
            (nl-llm-quantize-convert-gguf-file
             architecture-directory {json.dumps(str(filtered_output))} "Q4_0"
             nil (list :excluded-weights (list "blk.0.attn_q.weight"))
             {json.dumps(str(weights_imatrix))}))
           (plan
            (nl-llm-quantize-plan-target-candidates
             (list :target-size 36) 64 0 0
             (list (list :name
                         (plist-get (car (plist-get architecture-directory :tensors)) :name)
                         :boost 1.0
                         :candidates (list (list :type 2 :bytes 36 :error 0.0))))
             0 0))
           (planned
            (nl-llm-quantize-convert-gguf-file
             architecture-directory {json.dumps(str(planned_output))} "Q4_0"
             nil (list :target-size 36
                       :target-selections (plist-get plan :candidates))))
           (cli
            (nl-llm-quantize-dispatch-command
             (list "--override-kv" "quant.test.cli=int:-42"
                   "--override-kv" "quant.test.float=float:1.25"
                   "--override-kv" "quant.test.bool=bool:true"
                   "--override-kv" "quant.test.string=str:hello"
                   architecture-input {json.dumps(str(cli_output))} "Q4_0")))
           (cli-dry
            (nl-llm-quantize-dispatch-command
             (list "--dry-run" architecture-input "Q4_0")))
           (streamed-cli
            (nl-llm-quantize-dispatch-command
             (list "--override-kv" "quant.test.cli=int:-42"
                   "--override-kv" "quant.test.float=float:1.25"
                   "--override-kv" "quant.test.bool=bool:true"
                   "--override-kv" "quant.test.string=str:hello"
                   "--max-buffer-size" "292" architecture-input
                   {json.dumps(str(streamed_cli_output))} "Q4_0" "2")))
           (kept-split
            (nl-llm-quantize-dispatch-command
             (list "--keep-split" architecture-input
                   {json.dumps(str(kept_split_prefix))} "Q4_0")))
           (prune-info
            (nl-llm-quantize-prune-gguf-directory architecture-directory '(1)))
           (pruned
            (nl-llm-quantize-dispatch-command
             (list "--allow-requantize" "--prune-layers" "1" architecture-input
                   {json.dumps(str(pruned_output))} "F16")))
           (qbytes (nl-llm-ggml-encode 'q4_0 (vconcat (make-vector 32 1.0)
                                                       (make-vector 32 -1.0))))
           (q-directory
            (nl-llm-quantize-write-gguf
             architecture-directory {json.dumps(str(requantized_input))}
             (list (cons (plist-get (car (plist-get architecture-directory :tensors)) :name)
                         (list :type 'q4_0 :bytes qbytes)))))
           (blocked
            (condition-case nil
                (progn
                  (nl-llm-quantize-dispatch-command
                   (list {json.dumps(str(requantized_input))}
                         {json.dumps(str(requantized_output))} "F16"))
                  nil)
              (error t)))
           (allowed
            (nl-llm-quantize-dispatch-command
             (list "--allow-requantize" {json.dumps(str(requantized_input))}
                   {json.dumps(str(requantized_output))} "F16")))
           (resolved (plist-get quantized :resolved-types)))
      (unless (and (eq (plist-get (car resolved) :type) 'q4_0)
                   (eq (plist-get (nth 1 resolved) :type) 'q4_0)
                   (eq (plist-get (nth 2 resolved) :type) 'iq2_xs))
        (error "GGUF file-level tensor choices mismatch: %S" resolved))
      (unless (eq (plist-get (car (plist-get filtered :resolved-types)) :type) 'q4_0)
        (error "Filtered GGUF file-level tensor choice mismatch"))
      (unless (eq (plist-get (car (plist-get planned :resolved-types)) :type) 'q4_0)
        (error "Target plan GGUF selected type mismatch"))
      (unless (and (equal (plist-get cli :path) {json.dumps(str(cli_output))})
                   (eq (plist-get (car (plist-get cli :resolved-types)) :type) 'q4_0)
                   (string= (plist-get cli :build-info)
                            {json.dumps(REFERENCE_BUILD_INFO)})
                   (numberp (plist-get cli :quantize-time-ms))
                   (>= (plist-get cli :quantize-time-ms) 0)
                   (= (plist-get cli :quantize-time-ms)
                      (plist-get cli :total-time-ms))
                   (string-match-p "main: quantize time =" (plist-get cli :timing-report))
                   (string-match-p "main:    total time =" (plist-get cli :timing-report))
                   (= (nl-llm-quantize--gguf-get
                       (plist-get cli :metadata) "quant.test.cli") 42)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get cli :metadata) "quant.test.float") 1.25)
                   (eq (nl-llm-quantize--gguf-get
                        (plist-get cli :metadata) "quant.test.bool") t)
                   (equal (nl-llm-quantize--gguf-get
                           (plist-get cli :metadata) "quant.test.string") "hello")
                   (null (assoc "split.no" (plist-get cli :metadata)))
                   (null (assoc "split.count" (plist-get cli :metadata)))
                   (null (assoc "split.tensors.count" (plist-get cli :metadata))))
        (error "CLI GGUF dispatch conversion mismatch"))
      (unless (and (plist-get cli-dry :dry-run)
                   (null (plist-get cli-dry :path))
                   (> (plist-get cli-dry :payload-bytes) 0)
                   (plist-get cli-dry :resolved-types))
        (error "CLI dry-run did not calculate a payload plan"))
      (unless (equal (quant-test-read-bytes {json.dumps(str(cli_output))})
                     (quant-test-read-bytes {json.dumps(str(streamed_cli_output))}))
        (error "max-buffer streamed quantization changed output bytes"))
      (unless (= (plist-get
                  (plist-get (plist-get streamed-cli :command-request) :options)
                  :threads)
                 2)
        (error "GGUF CLI did not preserve the requested thread count"))
      (unless (and (equal (plist-get kept-split :path)
                          {json.dumps(str(kept_split_output))})
                   (file-exists-p {json.dumps(str(kept_split_output))}))
        (error "--keep-split one-shard output path mismatch"))
      (unless (and (= (plist-get merged-split :source-split-count) 2)
                   (= (length (plist-get merged-split :tensors)) 3)
                   (= (plist-get (car (plist-get merged-split :tensors)) :source-shard) 0)
                   (= (plist-get (nth 1 (plist-get merged-split :tensors)) :source-shard) 1)
                   (= (plist-get (nth 2 (plist-get merged-split :tensors)) :source-shard) 1)
                   (equal (mapcar (lambda (tensor) (plist-get tensor :name))
                                  (plist-get merged-split :tensors))
                          (mapcar (lambda (tensor) (plist-get tensor :name))
                                  (plist-get merged-split-second :tensors)))
                   (cl-every
                    (lambda (source-tensor merged-tensor)
                      (and (equal (plist-get source-tensor :name)
                                  (plist-get merged-tensor :name))
                           (equal (nl-llm-quantize-read-gguf-tensor-range
                                   architecture-directory source-tensor 0
                                   (plist-get source-tensor :byte-size))
                                  (nl-llm-quantize-read-gguf-tensor-range
                                   merged-split merged-tensor 0
                                   (plist-get merged-tensor :byte-size)))))
                    architecture-tensors (plist-get merged-split :tensors)))
        (error "GGUF split shard directory merge mismatch"))
      (unless (and (equal (plist-get split-quantized :paths)
                          (list {json.dumps(str(split_output_0))}
                                {json.dumps(str(split_output_1))}))
                   (= (nl-llm-quantize--gguf-get
                       (plist-get split-output-0 :metadata) "split.no") 0)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get split-output-0 :metadata) "split.count") 2)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get split-output-0 :metadata) "split.tensors.count") 3)
                   (= (length (plist-get split-output-0 :tensors)) 1)
                   (= (nl-llm-quantize--gguf-get
                       (plist-get split-output-1 :metadata) "split.no") 1)
                   (= (length (plist-get split-output-1 :tensors)) 2))
        (error "GGUF multi-shard keep-split output mismatch"))
      (unless (and blocked
                   (eq (plist-get (car (plist-get allowed :resolved-types)) :type)
                       'f16))
        (error "CLI allow-requantize policy mismatch"))
      (unless (and (equal (mapcar (lambda (x) (plist-get x :name))
                                  (plist-get (plist-get prune-info :directory) :tensors))
                          (mapcar (lambda (x) (plist-get x :name))
                                  (plist-get pruned :tensors)))
                   (= (nl-llm-quantize--gguf-get
                       (plist-get pruned :metadata) "llama.block_count")
                      (plist-get prune-info :block-count)))
        (error "CLI layer-pruning output mismatch")))))
''')
          subprocess.run(replacement_runtime + ["-L", str(ROOT / "lisp"), "-L",
                                                str(ROOT / "tools"), "-l",
                                                str(ROOT / "tools/quantize.el"), "-l",
                                                str(replacement_script)], check=True)
          replaced = subprocess.run([str(ref_bin), str(replacement_output)], check=True,
                                    text=True, stdout=subprocess.PIPE).stdout
          expected_line = f"B blk.0.attn_q.weight {expected_quant.read_bytes().hex()}\n"
          if expected_line not in replaced:
              raise SystemExit(f"{replacement_runtime_label} GGUF replacement payload mismatch")
          if "T blk.0.attn_q.weight 32 2 1 1 2 0 36\n" not in replaced:
              raise SystemExit(f"{replacement_runtime_label} GGUF replacement type/size mismatch")
          planned_file = subprocess.run([str(ref_bin), str(planned_output)], check=True,
                                        text=True, stdout=subprocess.PIPE).stdout
          planned_line = f"B blk.0.attn_q.weight {expected_quant.read_bytes().hex()}\n"
          if planned_line not in planned_file or "T blk.0.attn_q.weight 32 2 1 1 2 0 36\n" not in planned_file:
              raise SystemExit(f"{replacement_runtime_label} target plan GGUF conversion mismatch")
          output_header = replaced.splitlines()[0].split()
          if (output_header[:5] != ["H", "3", "128", "8", "3"] or
                  int(output_header[5]) % 128 != 0):
              raise SystemExit(f"{replacement_runtime_label} GGUF alignment update mismatch")
          for reference_value in (
              "V general.file_type 2\n", "V quant.test.extra_f32 1.25\n",
              "V quant.test.extra_f64 2.5\n",
              "V quant.test.extra_strings alpha βeta\n",
          ):
              if reference_value not in replaced:
                  raise SystemExit(f"{replacement_runtime_label} GGUF metadata override mismatch: "
                                   f"{reference_value!r}")
          print(f"{replacement_runtime_label} GGUF replacement PASS type=q4_0 bytes=36")
          weighted_file = subprocess.run([str(ref_bin), str(weighted_output)],
                                         check=True, text=True,
                                         stdout=subprocess.PIPE).stdout
          weighted_line = ("B blk.0.attn_q.weight " +
                           expected_weighted.read_bytes().hex() + "\n")
          if weighted_line not in weighted_file:
              raise SystemExit(f"{replacement_runtime_label} weighted GGUF replacement mismatch")
          if "V general.file_type 2\n" not in weighted_file:
              raise SystemExit(f"{replacement_runtime_label} GGUF file-level ftype mismatch")
          for key_value in (
              "V quantize.imatrix.file weights.imatrix.gguf\n",
              "V quantize.imatrix.dataset calibration-set\n",
              "V quantize.imatrix.entries_count 1\n",
              "V quantize.imatrix.chunks_count 1\n",
          ):
              if key_value not in weighted_file:
                  raise SystemExit(f"{replacement_runtime_label} GGUF imatrix metadata mismatch: "
                                   f"{key_value!r}")
          cli_file = subprocess.run([str(ref_bin), str(cli_output)], check=True,
                                    text=True, stdout=subprocess.PIPE).stdout
          cli_line = f"B blk.0.attn_q.weight {expected_quant.read_bytes().hex()}\n"
          cli_payload_ok = cli_line in cli_file
          cli_metadata_ok = all(value in cli_file for value in (
              "M quant.test.cli 4\n", "M quant.test.float 6\n",
              "M quant.test.bool 7\n", "M quant.test.string 8\n"))
          cli_metadata_ok = cli_metadata_ok and all(
              f"M {key} " not in cli_file
              for key in ("split.no", "split.count", "split.tensors.count"))
          if not cli_payload_ok or not cli_metadata_ok:
              raise SystemExit(f"{replacement_runtime_label} CLI dispatch output mismatch "
                               f"payload={cli_payload_ok} metadata={cli_metadata_ok} "
                               f"lines={[line for line in cli_file.splitlines() if 'quant.test.cli' in line]}")
          kept_split_file = subprocess.run([str(ref_bin), str(kept_split_output)],
                                            check=True, text=True,
                                            stdout=subprocess.PIPE).stdout
          if (f"B blk.0.attn_q.weight {expected_quant.read_bytes().hex()}\n" not in kept_split_file or
                  any(f"M {key} " in kept_split_file for key in
                      ("split.no", "split.count", "split.tensors.count"))):
              raise SystemExit(f"{replacement_runtime_label} keep-split single-shard output mismatch")
          print(f"{replacement_runtime_label} quantize CLI dispatch PASS file_type=q4_0 kv=true")
          print(f"{replacement_runtime_label} file quantization PASS type=q4_0 weighted=true")
          filtered_file = subprocess.run([str(ref_bin), str(filtered_output)],
                                         check=True, text=True,
                                         stdout=subprocess.PIPE).stdout
          filtered_line = ("B blk.0.attn_q.weight " +
                           expected_quant.read_bytes().hex() + "\n")
          if filtered_line not in filtered_file:
              raise SystemExit(f"{replacement_runtime_label} excluded imatrix weight was applied")
          if "V quantize.imatrix.entries_count " in filtered_file:
              raise SystemExit(f"{replacement_runtime_label} empty imatrix metadata was written")
