#!/usr/bin/env python3
"""Compare every b13726 GGML tensor block size with both Lisp readers."""
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf  # noqa: E402

types = sorted(gguf.GGML_QUANT_SIZES.items(), key=lambda item: int(item[0]))
with tempfile.TemporaryDirectory(prefix="gguf-tensor-types-") as directory:
    fixture = Path(directory) / "types.gguf"
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(types), 0))
    records = bytearray()
    offset = 0
    expected = []
    for type_id, (block, size) in types:
        offset = (offset + 31) // 32 * 32
        type_id = int(type_id)
        name = f"type-{type_id}".encode()
        records += struct.pack("<Q", len(name)) + name
        records += struct.pack("<IQIQ", 1, block, type_id, offset)
        expected.append(f"{type_id} {block} {size}")
        offset += size
    offset = (offset + 31) // 32 * 32
    header += records
    data_at = (len(header) + 31) // 32 * 32
    fixture.write_bytes(header + bytes(data_at - len(header)) + bytes(offset))
    reference = gguf.GGUFReader(fixture, "r")
    expected = [f"{int(tensor.tensor_type)} {int(tensor.shape[0])} {tensor.n_bytes}"
                for tensor in reference.tensors]
    subprocess.run(["/tmp/llama-ref/build/bin/llama-gguf", str(fixture), "r", "1"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    expression = (
        '(progn (require (quote nl-llm-gguf)) '
        f'(let ((g (nl-llm-gguf-open "{fixture}"))) '
        '(dolist (name (nl-llm-gguf-tensor-order g)) '
        '(let ((tensor (nl-llm-gguf-tensor g name))) '
        '(princ (format "%d %d %d\\n" (plist-get tensor :type) '
        '(aref (plist-get tensor :dims) 0) (plist-get tensor :bytes))))) '
        '(kill-emacs 0)))'
    )
    expected_output = "".join(line + "\n" for line in expected)
    for runtime, command in (
        ("emacs", ["emacs", "-Q", "--batch", "-L", "lisp", "--eval", expression]),
        ("nelisp", [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "--eval", expression]),
    ):
        result = subprocess.run(command, cwd=os.getcwd(), capture_output=True,
                                text=True, check=True, timeout=20)
        if result.stdout != expected_output:
            raise SystemExit(f"{runtime}: tensor type sizes differ from b13726 GGML_QUANT_SIZES\n"
                             f"expected: {expected_output}\nactual: {result.stdout}")
        print(f"{runtime}: {len(types)} tensor block sizes match b13726")
