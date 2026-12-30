#!/usr/bin/env python3
"""Compare Lisp target-state codec with the b13726 C++ binary layout."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path(os.environ.get("LLAMA_REF", "/tmp/llama-ref"))

with tempfile.TemporaryDirectory(prefix="nl-quant-state-") as temp:
    temp = Path(temp)
    helper = temp / "quantize-state-reference"
    subprocess.run([
        os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Werror",
        "-I", str(LLAMA / "src/ggml/include"),
        str(ROOT / "test/quantize-state-reference.c"), "-o", str(helper),
    ], check=True)
    cases = []
    for mode in ("bpw", "probed"):
        expected = temp / f"{mode}.state"
        subprocess.run([str(helper), str(expected), mode], check=True)
        forms = [
            ";;; -*- lexical-binding: t; -*-",
            "(require 'nl-llm-quantize-options)",
            f'''(let* ((state
                       (list :model-id #x1020304050607080
                             :probed {'t' if mode == 'probed' else 'nil'}
                             :records
                             (list
                              (list :name "blk.α.attn_q.weight" :choice 1
                                    :min-bpw 4.5 :max-bpw 8.0 :n-elements 2048
                                    :candidates
                                    (list (list :type 'q4_0 :bpw 4.5 :bytes 1152 :error 0.125)
                                          (list :type 'f16 :bpw 8.0 :bytes 4096 :error 0.0)))
                              (list :name "token_embd.weight" :choice -1
                                    :min-bpw 1.5 :max-bpw 8.0 :n-elements 64
                                    :candidates
                                    (list (list :type 'iq1_s :bpw 1.5 :bytes 12 :error 0.03125))))))
                     (encoded (nl-llm-quantize-encode-state state))
                     (expected
                      (with-temp-buffer (set-buffer-multibyte nil)
                        (insert-file-contents-literally {json.dumps(str(expected))})
                        (buffer-string)))
                     (decoded (nl-llm-quantize-decode-state
                               expected #x1020304050607080 {'t' if mode == 'probed' else 'nil'}))
                     (first-record (car (plist-get decoded :records)))
                     (first-candidate (car (plist-get first-record :candidates)))
                     (second-record (cadr (plist-get decoded :records)))
                     (second-candidates (plist-get second-record :candidates)))
                 (unless (and (string= encoded expected)
                              (= (plist-get decoded :magic)
                                 (if {'t' if mode == 'probed' else 'nil'} #x444b4c2d5631 #x4250572d5632))
                              (= (length (plist-get decoded :records)) 2)
                              (= (plist-get first-record :choice) 1)
                              (= (plist-get first-record :n-elements) 2048)
                              (eq (plist-get second-record :choice) -1)
                              (= (plist-get first-candidate :bytes) 1152)
                              (eq (plist-get first-candidate :type) 'q4_0)
                              (= (plist-get first-candidate :error) 0.125)
                              (= (plist-get (cadr (plist-get first-record :candidates))
                                            :bytes) 4096)
                              (= (length second-candidates) 1)
                              (eq (plist-get (car second-candidates) :type) 'iq1_s)
                              (= (plist-get (car second-candidates) :error) 0.03125))
                   (error "state codec mismatch for {mode}"))
                 (princ "state codec {mode} PASS C-reference-byte-equality=true\\n"))''',
        ]
        script = temp / f"{mode}.el"
        script.write_text("\n".join(forms) + "\n")
        cases.append((mode, script))
    for label, runtime in (
        ("Emacs", [os.environ.get("EMACS", "emacs"), "-Q", "--batch"]),
        ("NeLisp", [os.environ.get("NELISP", str(ROOT.parent / "nelisp/target/nelisp")),
                    "-Q", "--batch"]),
    ):
        print(label, flush=True)
        for _mode, script in cases:
            subprocess.run(runtime + ["-L", str(ROOT / "lisp"), "-L", str(ROOT / "tools"),
                                      "-l", str(ROOT / "tools/quantize.el"), "-l", str(script)],
                           check=True)
