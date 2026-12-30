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
        metadata("general.name", 8, string("directory fixture")),
        metadata("quant.test.enabled", 7, b"\x01"),
        metadata("quant.test.scales", 9, array(6, [
            struct.pack("<f", 1.25), struct.pack("<f", 2.5),
            struct.pack("<f", 5.0),
        ])),
    ])
    tensor_defs = ([
        ("blk.0.attn_q.weight", [4, 2], 0, 0, 32),
        ("blk.0.ffn_down.weight", [32, 2], 2, 64, 36),
        ("blk.1.attn_v.weight", [256], 17, 128, 74),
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
    path.write_bytes(header + b"\x00" * (data_start - len(header)) + payload)


def make_type_fixture(path, type_rows):
    kvs = b"".join([
        metadata("general.alignment", 4, u32(64)),
        metadata("general.name", 8, string("directory fixture")),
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
        metadata("general.name", 8, string("directory fixture")),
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
      expected = subprocess.run([str(ref_bin), str(model)], check=True, text=True,
                                stdout=subprocess.PIPE).stdout
      lisp.write_text(f''';;; -*- lexical-binding: t; -*-
(require 'nl-llm-quantize-options)
(let* ((directory (nl-llm-quantize-read-gguf-directory {json.dumps(str(model))}))
       (metadata (plist-get directory :metadata))
       (scale-entry (assoc "quant.test.scales" metadata))
       (scale-array (plist-get (cdr scale-entry) :value)))
  (unless (= (plist-get directory :alignment) 64)
    (error "alignment mismatch"))
  (unless (equal (nl-llm-quantize--gguf-get metadata "general.name")
                 "directory fixture")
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
        (error "oversized tensor range accepted")))))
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
        print(f"{runtime_label} {label} GGUF directory PASS metadata=4")
