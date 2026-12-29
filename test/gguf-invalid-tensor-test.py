#!/usr/bin/env python3
"""Compare tensor header rejection cases with b13726 llama-gguf."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path


def align(value, boundary=32):
    return (value + boundary - 1) // boundary * boundary


def make_file(path, records, payload=True, offsets=None):
    data = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(records), 0))
    offset = 0
    for index, (name, dims, tensor_type) in enumerate(records):
        data_offset = offsets[index] if offsets is not None else align(offset)
        encoded = name if isinstance(name, bytes) else name.encode()
        data += struct.pack("<Q", len(encoded)) + encoded
        data += struct.pack("<I", len(dims))
        for dim in dims:
            data += struct.pack("<Q", dim)
        data += struct.pack("<IQ", tensor_type, data_offset)
        block, size = {
            0: (1, 4), 2: (32, 18),
        }[tensor_type]
        elements = 1
        for dim in dims:
            elements *= dim
        offset = max(offset, data_offset + elements // block * size)
    data_at = align(len(data))
    data += bytes(data_at - len(data))
    if payload:
        data += bytes(align(offset))
    path.write_bytes(data)


cases = {
    "tensor-name-nul": [(b"x\0y", [1], 0)],
    "tensor-name-64-bytes": [(b"x" * 64, [1], 0)],
    "tensor-rank-five": [("x", [1, 1, 1, 1, 1], 0)],
    "tensor-dimension-high-bit": [("x", [1 << 63], 0)],
    "tensor-row-block-misaligned": [("x", [1], 2)],
    "tensor-truncated-payload": [("x", [1], 0)],
}
duplicate = [("same", [1], 0), ("same", [1], 0)]

with tempfile.TemporaryDirectory(prefix="gguf-invalid-tensor-") as directory:
    all_cases = [(case, records, None) for case, records in cases.items()]
    all_cases.extend([
        ("tensor-duplicate-name", duplicate, None),
        ("tensor-offset-gap", [("x", [1], 0)], [32]),
        ("tensor-offset-overlap", [("x", [1], 0), ("y", [1], 0)], [0, 0]),
    ])
    for case, records, offsets in all_cases:
        fixture = Path(directory) / f"{case}.gguf"
        make_file(fixture, records,
                  payload=case not in ("tensor-dimension-high-bit", "tensor-truncated-payload"),
                  offsets=offsets)
        ref = subprocess.run(["/tmp/llama-ref/build/bin/llama-gguf", str(fixture), "r", "1"],
                             capture_output=True, timeout=10)
        expected = "accept" if ref.returncode == 0 else "reject"
        if expected != "reject":
            raise SystemExit(f"reference unexpectedly accepted {case}")
        expression = (
            '(progn (require (quote nl-llm-gguf)) '
            f'(condition-case nil (progn (nl-llm-gguf-open "{fixture}") '
            '(princ "accept")) (error (princ "reject"))) (kill-emacs 0))'
        )
        for runtime, command in (
            ("emacs", ["emacs", "-Q", "--batch", "-L", "lisp", "--eval", expression]),
            ("nelisp", [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                        "-L", "lisp", "--eval", expression]),
        ):
            result = subprocess.run(command, cwd=os.getcwd(), capture_output=True,
                                    text=True, check=True, timeout=10)
            if result.stdout != expected:
                raise SystemExit(f"{runtime} {case}: expected {expected}, got {result.stdout!r}")
    print(f"{len(all_cases)} invalid tensor headers match b13726 on both runtimes")
