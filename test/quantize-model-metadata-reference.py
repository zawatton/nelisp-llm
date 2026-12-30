#!/usr/bin/env python3
"""Compare reconstructed model metadata bytes with gguf_get_meta_data."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))

with tempfile.TemporaryDirectory(prefix="nl-quant-metadata-") as directory:
    temp = Path(directory)
    helper = temp / "metadata-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Werror",
        "-I", str(LLAMA / "src/ggml/include"),
        str(ROOT / "test/quantize-model-metadata-reference.c"),
        "-L", str(LLAMA / "build/bin"), "-Wl,-rpath," + str(LLAMA / "build/bin"),
        "-lggml-base", "-o", str(helper),
    ], check=True)
    subprocess.run([str(helper), str(temp)], check=True)
    forms = [";;; -*- lexical-binding: t; -*-",
             "(require 'nl-llm-quantize-options)"]
    for index in range(24):
        model = temp / f"model-{index:02d}.gguf"
        meta = temp / f"model-{index:02d}.meta"
        forms.append(f'''(let* ((directory (nl-llm-quantize-read-gguf-directory
                       {json.dumps(str(model))}))
              (got (nl-llm-quantize-gguf-model-metadata-bytes directory))
              (side-data
               (list :values-data
                     (list (cons "tensor"
                                 (mapconcat (lambda (x)
                                              (nl-llm-quantize--gguf-pack-value 6 x))
                                            '(1.0 -2.5) "")))
                     :activations-data
                     (list (cons "tensor"
                                 (nl-llm-quantize--gguf-pack-value 6 0.25)))
                     :statistics-data
                     (list (cons "tensor"
                                 (mapconcat (lambda (x)
                                              (nl-llm-quantize--gguf-pack-value 6 x))
                                            '(3.0 4.0) "")))
                     :stats-schema '("sum_sq" "mean")
                     :mapped '((2 . "0") (4 . "1"))
                     :probe-rows
                     (list (list :name "tensor" :type-name "Q4_0"
                                 :type-id 2 :dkl 0.125))))
              (joined (nl-llm-quantize-gguf-model-id directory side-data))
              (direct (nl-llm-quantize-model-id
                       (plist-put (copy-sequence side-data) :metadata got)))
              (want (with-temp-buffer (set-buffer-multibyte nil)
                      (insert-file-contents-literally {json.dumps(str(meta))})
                      (buffer-string))))
         (unless (string= got want)
           (error "GGUF model metadata case {index}: size=%d expected=%d"
                  (length got) (length want)))
         (unless (= joined direct)
           (error "GGUF model ID composition case {index}: got=%016x expected=%016x"
                  joined direct)))''')
    forms.append('(princ "MODEL METADATA PASS cases=24 reference=gguf_get_meta_data model-id-composition=24\\n")')
    script = temp / "metadata.el"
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
