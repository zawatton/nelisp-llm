#!/usr/bin/env python3
"""Exercise lazy decoding and buffered skipping of a 150k token array."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
from gguf import GGUFValueType, GGUFWriter  # noqa: E402

tokens = [f"token-{index}" for index in range(150_000)]
with tempfile.TemporaryDirectory(prefix="gguf-large-array-") as directory:
    fixture = Path(directory) / "vocab.gguf"
    writer = GGUFWriter(str(fixture), "test")
    writer.add_key_value("tokenizer.ggml.tokens", tokens,
                         GGUFValueType.ARRAY, GGUFValueType.STRING)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    expression = (
        '(progn (require (quote nl-llm-gguf)) '
        f'(let* ((g (nl-llm-gguf-open "{fixture}")) '
        '(v (nl-llm-gguf-get g "tokenizer.ggml.tokens"))) '
        '(unless (and (= (length v) 150000) '
        '(equal (aref v 0) "token-0") '
        '(equal (aref v 149999) "token-149999")) '
        '(error "large token array mismatch")) '
        '(princ "150000 token entries passed")))'
    )
    for runtime, command in (
        ("emacs", ["emacs", "-Q", "--batch", "-L", "lisp", "--eval", expression]),
        ("nelisp", [os.environ.get("NELISP", "/workspace/nelisp/target/nelisp"),
                    "-L", "lisp", "--eval", expression]),
    ):
        started = time.perf_counter()
        result = subprocess.run(command, cwd=os.getcwd(), capture_output=True,
                                text=True, check=True, timeout=20)
        elapsed = time.perf_counter() - started
        if "150000 token entries passed" not in result.stdout:
            raise SystemExit(f"{runtime}: unexpected output {result.stdout!r}")
        print(f"{runtime}: 150,000 tokens decoded in {elapsed:.3f}s")
