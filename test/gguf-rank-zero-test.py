#!/usr/bin/env python3
"""Check the rank-zero tensor case accepted by b13726 gguf.cpp."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory(prefix="gguf-rank-zero-") as directory:
    fixture = Path(directory) / "rank-zero.gguf"
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 3, 0))
    name = b"scalar"
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IIQ", 0, 0, 0)
    header += struct.pack("<Q", 0) + struct.pack("<IQIQ", 1, 1, 0, 32)
    name = b"empty-dim"
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 0, 0, 64)
    data_at = (len(header) + 31) // 32 * 32
    fixture.write_bytes(header + bytes(data_at - len(header)) + bytes(64))
    subprocess.run(["/tmp/llama-ref/build/bin/llama-gguf", str(fixture), "r", "1"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    expression = (
        '(progn (require (quote nl-llm-gguf)) '
        f'(let* ((g (nl-llm-gguf-open "{fixture}")) '
        '(tensor (nl-llm-gguf-tensor g "scalar")) '
        '(empty-name (nl-llm-gguf-tensor g "")) '
        '(empty-dim (nl-llm-gguf-tensor g "empty-dim"))) '
        '(unless (and (= (length (plist-get tensor :dims)) 0) '
        '(= (plist-get tensor :bytes) 4) '
        '(equal (plist-get empty-name :dims) [1]) (= (plist-get empty-name :bytes) 4) '
        '(equal (plist-get empty-dim :dims) [0]) (= (plist-get empty-dim :bytes) 0)) '
        '(error "zero-sized tensor mismatch")) '
        '(princ "rank-zero and zero-sized tensors passed") (kill-emacs 0)))'
    )
    for runtime, command in (
        ("emacs", ["emacs", "-Q", "--batch", "-L", "lisp", "--eval", expression]),
        ("nelisp", [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "--eval", expression]),
    ):
        result = subprocess.run(command, cwd=os.getcwd(), capture_output=True,
                                text=True, timeout=20)
        if result.returncode:
            raise SystemExit(f"{runtime}: {result.stderr}")
        if "rank-zero and zero-sized tensors passed" not in result.stdout:
            raise SystemExit(f"{runtime}: missing rank-zero tensor result")
        print(f"{runtime}: rank-zero and zero-sized tensors match b13726")
