#!/usr/bin/env python3
"""Compare checkpoint path resolution with a C port of b13726's source rule."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def string_bytes(value):
    data = value.encode("utf-8")
    return struct.pack("<I", len(data)) + data


cases = []
for i in range(64):
    name = ("" if i % 8 == 0 else
            (f"org/model {i}/checkpoint name" if i % 3 == 0 else f"model {i}"))
    arch = f"arch_{i}"
    explicit = f"custom/path {i}.state" if i % 5 == 0 else ""
    ident = (i * 0x0123456789ABCD + 0x1020304050607080) & 0xFFFFFFFFFFFFFFFF
    cases.append((ident, name, arch, explicit))

with tempfile.TemporaryDirectory(prefix="nl-quant-state-path-") as directory:
    temp = Path(directory)
    helper = temp / "state-path-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Werror",
                    str(ROOT / "test/quantize-state-path-reference.c"), "-o", str(helper)],
                   check=True)
    source = temp / "state-path-input.bin"
    payload = bytearray(struct.pack("<I", len(cases)))
    for model_id, name, arch, explicit in cases:
        payload += struct.pack("<Q", model_id) + string_bytes(name)
        payload += string_bytes(arch) + string_bytes(explicit)
    source.write_bytes(payload)
    expected = subprocess.run([str(helper), str(source)], check=True,
                              capture_output=True, text=True).stdout.splitlines()
    forms = [
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize-options)",
        f'''(let ((raw (with-temp-buffer (set-buffer-multibyte nil)
              (insert-file-contents-literally {json.dumps(str(source))}) (buffer-string)))
      (expected (vector {' '.join(json.dumps(value) for value in expected)})))
  (let ((count (nl-llm-quantize--gguf-directory-u32 raw 0)) (offset 4))
    (dotimes (i count)
      (let* ((model-id (nl-llm-quantize--gguf-u64 raw offset))
             (name-pair (test-state-path-string raw (+ offset 8)))
             (arch-pair (test-state-path-string raw (cdr name-pair)))
             (explicit-pair (test-state-path-string raw (cdr arch-pair)))
             (got (nl-llm-quantize-state-file-name
                   model-id (car name-pair) (car arch-pair) (car explicit-pair))))
        (unless (string= got (aref expected i))
          (error "state path case %d: got=%S expected=%S" i got (aref expected i)))
        (setq offset (cdr explicit-pair))))
    (unless (= offset (length raw)) (error "Unread state path input bytes"))
    (princ (format "STATE PATH PASS cases=%d reference=b13726\\n" count))))''',
    ]
    forms.insert(2, '''(defun test-state-path-string (raw at)
  (let* ((size (nl-llm-quantize--gguf-directory-u32 raw at)) (start (+ at 4)))
    (cons (decode-coding-string (substring raw start (+ start size)) 'utf-8-unix)
          (+ start size))))''')
    script = temp / "state-path.el"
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
