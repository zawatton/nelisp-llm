#!/usr/bin/env python3
"""Compare Lisp DJB2 state hashes with the b13726 source implementation."""
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def cases():
    rng = random.Random(0xB13726)
    out = [(5381, b""), (5381, b"a"), (5381, b"llama.cpp")]
    for size in (0, 1, 2, 3, 7, 31, 32, 63, 64, 127, 255, 1024, 4096):
        out.append((5381, bytes(rng.randrange(256) for _ in range(size))))
    for _ in range(120):
        size = rng.choice((0, 1, 2, 4, 8, 16, 31, 63, 64, 127, 255, 512, 1024))
        seed = rng.choice((0, 1, 5381, 0xFFFFFFFFFFFFFFFF, rng.getrandbits(64)))
        out.append((seed, bytes(rng.randrange(256) for _ in range(size))))
    return out


with tempfile.TemporaryDirectory(prefix="nl-quant-state-hash-") as tmp:
    tmp = Path(tmp)
    reference = tmp / "state-hash-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Werror",
                    str(ROOT / "test/quantize-state-hash-reference.c"), "-o", str(reference)],
                   check=True)
    samples = cases()
    raw = struct.pack("<I", len(samples)) + b"".join(
        struct.pack("<QI", seed, len(data)) + data for seed, data in samples)
    fixture = tmp / "hash-input.bin"
    fixture.write_bytes(raw)
    expected = subprocess.run([str(reference), str(fixture)], check=True,
                              capture_output=True, text=True).stdout.splitlines()
    expected_file = tmp / "hash-output.bin"
    expected_file.write_bytes(b"".join(struct.pack("<Q", int(value, 16))
                                        for value in expected))
    forms = [
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize-options)",
        f'''(let* ((raw (with-temp-buffer
                       (set-buffer-multibyte nil)
                       (insert-file-contents-literally {json.dumps(str(fixture))})
                       (buffer-string)))
             (count (nl-llm-quantize--gguf-directory-u32 raw 0))
             (offset 4)
             (expected (with-temp-buffer
                         (set-buffer-multibyte nil)
                         (insert-file-contents-literally {json.dumps(str(expected_file))})
                         (buffer-string))))
         (dotimes (i count)
           (let* ((seed (nl-llm-quantize--gguf-u64 raw offset))
                  (size (nl-llm-quantize--gguf-directory-u32 raw (+ offset 8)))
                  (start (+ offset 12))
                  (got (nl-llm-quantize-djb2-hash
                        (substring raw start (+ start size)) seed))
                  (want (nl-llm-quantize--gguf-u64 expected (* i 8))))
             (unless (= got want)
               (error "DJB2 case %d: got=%016x expected=%016x" i got want))
             (setq offset (+ start size))))
         (unless (= offset (length raw)) (error "Unread DJB2 fixture bytes"))
         (princ (format "state DJB2 PASS cases=%d reference=b13726\\n" count)))''',
    ]
    script = tmp / "state-hash.el"
    script.write_text("\n".join(forms) + "\n")
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        print(label, flush=True)
        subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                  "-l", str(ROOT / "tools/quantize.el"), "-l", str(script)],
                       check=True)
