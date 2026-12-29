#!/usr/bin/env python3
"""Check the rank-zero tensor case accepted by b13726 gguf.cpp."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory(prefix="gguf-rank-zero-") as directory:
    fixture = Path(directory) / "rank-zero.gguf"
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 0))
    name = b"scalar"
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IIQ", 0, 0, 0)
    name = b"empty"
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 0, 0, 32)
    data_at = (len(header) + 31) // 32 * 32
    fixture.write_bytes(header + bytes(data_at - len(header)) + bytes(32))
    subprocess.run(["/tmp/llama-ref/build/bin/llama-gguf", str(fixture), "r", "1"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    expression = (
        '(progn (require (quote nl-llm-gguf)) '
        f'(let* ((g (nl-llm-gguf-open "{fixture}")) '
        '(tensor (nl-llm-gguf-tensor g "scalar")) '
        '(empty (nl-llm-gguf-tensor g "empty"))) '
        '(unless (and (= (length (plist-get tensor :dims)) 0) '
        '(= (plist-get tensor :bytes) 4) '
        '(equal (plist-get empty :dims) [0]) (= (plist-get empty :bytes) 0)) '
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
