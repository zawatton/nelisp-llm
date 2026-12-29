#!/usr/bin/env python3
"""Compare row int8 packing with the weight exporter used by the project."""
import base64
import importlib.util
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEED = 0x1A87
ROWS, COLS = 37, 13
rng = random.Random(SEED)
values = [struct.unpack("<f", struct.pack("<f", rng.uniform(-90, 90)))[0]
          for _ in range(ROWS * COLS)]
values[:COLS] = [0.0] * COLS
values[COLS:COLS + 2] = [127.0, -127.0]
spec = importlib.util.spec_from_file_location("weight_export", ROOT / "tools/qwen-weights-export.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)
import numpy as np
w = np.asarray(values, dtype=np.float32).reshape(ROWS, COLS)
q, scales = export.quantize_rows(w)
payload, words = export.pack_int8x4(q)
scale_bytes = np.asarray(scales, dtype="<f4").tobytes()
raw = struct.pack("<" + "f" * len(values), *values)
with tempfile.TemporaryDirectory(prefix="nl-int8-rows-") as temp:
    expected = base64.b64encode(payload).decode()
    expected_scales = base64.b64encode(scale_bytes).decode()
    encoded_values = base64.b64encode(raw).decode()
    script = Path(temp) / "int8.el"
    script.write_text("\n".join([
        ";;; -*- lexical-binding: t; -*-",
        "(require 'nl-llm-quantize)", "(require 'base64)",
        f"(let* ((input (base64-decode-string \"{encoded_values}\")) "
        f"(result (nl-llm-ggml-to-int8-rows 'f32 input {ROWS} {COLS})) "
        f"(payload (base64-decode-string \"{expected}\")) "
        f"(scales (base64-decode-string \"{expected_scales}\")))",
        f"(unless (and (= (plist-get result :words-per-row) {words}) "
        "(equal (plist-get result :payload) payload) "
        "(equal (plist-get result :scales) scales)) "
        f"(princ (format \"seed={SEED} int8 mismatch payload=%S scales=%S scale-byte=%S/%S payload-byte=%S/%S\\n\" "
        "(equal (plist-get result :payload) payload) "
        "(equal (plist-get result :scales) scales) "
        "(substring (plist-get result :scales) 0 4) (substring scales 0 4) "
        "(substring (plist-get result :payload) 0 8) (substring payload 0 8))) (kill-emacs 1))",
        f"(princ \"INT8 ROWS PASS seed={SEED} rows={ROWS} cols={COLS}\\n\"))",
    ]) + "\n")
    for runtime in ([os.environ.get("EMACS", "emacs"), "-Q", "--batch", "-L", str(ROOT / "lisp")],
                    [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                     "-Q", "--batch", "-L", str(ROOT / "lisp")]):
        subprocess.run(runtime + ["-l", str(script)], check=True)
