#!/usr/bin/env python3
"""Differentially check the composite target-state model ID against C++ bytes."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def pack_string(value):
    data = value.encode("utf-8")
    return struct.pack("<I", len(data)) + data


SEEDS = (11, 29, 7851, 657520, 987654321, 0, 1, 2, 3, 4, 5, 7,
         17, 33, 64, 100, 4099, 2581, 918273, 314159, 271828, 1234567,
         8675309, 424242)


def fixtures():
    rows = []
    for seed in SEEDS:
      rng = random.Random(seed)
      for index in range(12):
         metadata = bytes(rng.randrange(256) for _ in range(rng.choice((0, 1, 7, 32, 127))))
         maps = []
         for map_index in range(3):
             present = rng.choice((False, True))
             count = rng.randrange(0, 5) if present else 0
             names = [f"map{map_index}.tensor.{n}.α" for n in range(count)]
             rng.shuffle(names)
             entries = []
             for name in names:
                 values = b"".join(struct.pack("<I", rng.getrandbits(32))
                                   for _ in range(rng.randrange(0, 9)))
                 entries.append((name, values))
             maps.append((present, entries))
         has_schema = bool(rng.randrange(2))
         schema = ([f"stat-{n}.α" for n in range(rng.randrange(5))]
                   if has_schema else [])
         blocks = rng.sample(range(-3, 20), rng.randrange(5))
         mapped = [(block, rng.choice(("", "0", "5", "blk-α")))
                   for block in blocks]
         probes = []
         used = set()
         for _ in range(rng.randrange(6)):
             name = rng.choice(("blk.0.attn_q", "blk.1.ffn_down", "embed.α"))
             type_name, type_id = rng.choice((("q4_0", 2), ("iq2_xxs", 16), ("f16", 1)))
             if (name, type_id) in used:
                 continue
             used.add((name, type_id))
             probes.append((name, type_name, type_id, rng.uniform(-2.0, 2.0)))
         rows.append((metadata, maps, has_schema, schema, mapped, probes))
    return rows


def encode(rows):
    out = bytearray(struct.pack("<I", len(rows)))
    for metadata, maps, has_schema, schema, mapped, probes in rows:
        out += struct.pack("<I", len(metadata)) + metadata
        for present, entries in maps:
            out += struct.pack("<BQ", int(present), len(entries))
            for name, values in entries:
                out += pack_string(name) + struct.pack("<Q", len(values) // 4) + values
        out += struct.pack("<BQ", int(has_schema), len(schema))
        out += b"".join(pack_string(name) for name in schema)
        out += struct.pack("<Q", len(mapped))
        for block, name in mapped:
            out += struct.pack("<i", block) + pack_string(name)
        out += struct.pack("<Q", len(probes))
        for name, type_name, type_id, dkl in probes:
            out += (pack_string(name) + pack_string(type_name) +
                    struct.pack("<Id", type_id, dkl))
    return bytes(out)


with tempfile.TemporaryDirectory(prefix="nl-quant-model-id-") as temporary:
    temp = Path(temporary)
    helper = temp / "model-id-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Werror",
                    str(ROOT / "test/quantize-model-id-reference.c"), "-o", str(helper)],
                   check=True)
    rows = fixtures()
    source = temp / "model-id-input.bin"
    source.write_bytes(encode(rows))
    expected = subprocess.run([str(helper), str(source)], check=True,
                              capture_output=True, text=True).stdout.splitlines()
    expected_file = temp / "model-id-output.bin"
    expected_file.write_bytes(b"".join(struct.pack("<Q", int(value, 16))
                                        for value in expected))
    script = temp / "model-id.el"
    script.write_text(f''';;; -*- lexical-binding: t; -*-
(require 'nl-llm-quantize-options)
(defun test-u32 (raw at) (nl-llm-quantize--gguf-directory-u32 raw at))
(defun test-u64 (raw at) (nl-llm-quantize--gguf-u64 raw at))
(defun test-string (raw at)
  (let* ((size (test-u32 raw at)) (start (+ at 4)))
    (cons (decode-coding-string (substring raw start (+ start size)) 'utf-8-unix)
          (+ start size))))
(let* ((raw (with-temp-buffer (set-buffer-multibyte nil)
              (insert-file-contents-literally {json.dumps(str(source))}) (buffer-string)))
       (expected (with-temp-buffer (set-buffer-multibyte nil)
                   (insert-file-contents-literally {json.dumps(str(expected_file))})
                   (buffer-string)))
       (count (test-u32 raw 0)) (offset 4))
  (dotimes (case-no count)
    (let* ((metadata-size (test-u32 raw offset))
           (metadata-start (+ offset 4))
           (metadata (substring raw metadata-start (+ metadata-start metadata-size)))
           (cursor (+ metadata-start metadata-size))
           (state (list :metadata metadata)))
      (dolist (key '(:values-data :activations-data :statistics-data))
        (let* ((present (/= (aref raw cursor) 0))
               (entries-count (test-u64 raw (+ cursor 1)))
               (entry-start (+ cursor 9)) (entries nil))
          (setq cursor entry-start)
          (dotimes (_ entries-count)
            (let* ((pair (test-string raw cursor))
                   (name (car pair)) (length (test-u64 raw (cdr pair)))
                   (values-start (+ (cdr pair) 8))
                   (values-end (+ values-start (* length 4))))
              (push (cons name (substring raw values-start values-end)) entries)
              (setq cursor values-end)))
          (when present (setq state (plist-put state key (nreverse entries))))))
      (let* ((schema-present (/= (aref raw cursor) 0))
             (schema-count (test-u64 raw (+ cursor 1)))
             (schema-start (+ cursor 9)) (schema nil))
        (setq cursor schema-start)
        (dotimes (_ schema-count)
          (let ((pair (test-string raw cursor)))
            (push (car pair) schema)
            (setq cursor (cdr pair))))
        (when schema-present (setq state (plist-put state :stats-schema (nreverse schema)))))
      (let ((mapped-count (test-u64 raw cursor)))
        (setq cursor (+ cursor 8))
        (let (mapped)
          (dotimes (_ mapped-count)
            (let* ((block (let ((value (test-u32 raw cursor)))
                            (if (>= value #x80000000) (- value #x100000000) value)))
                   (pair (test-string raw (+ cursor 4))))
              (push (cons block (car pair)) mapped)
              (setq cursor (cdr pair))))
          (setq state (plist-put state :mapped (nreverse mapped)))))
      (let ((probe-count (test-u64 raw cursor)))
        (setq cursor (+ cursor 8))
        (let (probes)
          (dotimes (_ probe-count)
            (let* ((name-pair (test-string raw cursor))
                   (type-pair (test-string raw (cdr name-pair)))
                   (type-id (test-u32 raw (cdr type-pair)))
                   (dkl-bits (test-u64 raw (+ (cdr type-pair) 4)))
                   (dkl (nl-llm-quantize--state-f64 dkl-bits)))
              (push (list :name (car name-pair) :type-name (car type-pair)
                          :type-id type-id :dkl dkl)
                    probes)
              (setq cursor (+ (cdr type-pair) 12))))
          (setq state (plist-put state :probe-rows (nreverse probes)))))
      (let ((got (nl-llm-quantize-model-id state))
            (want (test-u64 expected (* case-no 8))))
        (unless (= got want)
          (error "model-ID case %d: got=%016x expected=%016x" case-no got want)))
      (setq offset cursor)))
  (unless (= offset (length raw)) (error "Unread model-ID fixture bytes"))
  (princ (format "MODEL ID PASS cases=%d seeds=24 reference=b13726\\n" count)))
''')
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        print(label, flush=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"), "-l", str(script)],
                       check=True)
