#!/usr/bin/env python3
"""Compare reconstructed model metadata bytes with gguf_get_meta_data."""
import json
import os
from pathlib import Path
import struct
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
    hash_helper = temp / "model-id-reference"
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Werror",
                    str(ROOT / "test/quantize-model-id-reference.c"), "-o", str(hash_helper)],
                   check=True)
    metadata = (temp / "model-01.meta").read_bytes()

    def pack_string(value):
        raw = value.encode("utf-8")
        return struct.pack("<I", len(raw)) + raw

    model_id_input = bytearray(struct.pack("<I", 1))
    model_id_input += struct.pack("<I", len(metadata)) + metadata
    for name, values in (("blk.1.weight", (1.0, 2.0)),
                         ("blk.1.weight", (3.0, 4.0)),
                         ("blk.1.weight", (0.25, 0.5))):
        raw = b"".join(struct.pack("<f", value) for value in values)
        model_id_input += struct.pack("<BQ", 1, 1) + pack_string(name)
        model_id_input += struct.pack("<Q", len(values)) + raw
    model_id_input += struct.pack("<BQ", 1, 2)
    model_id_input += pack_string("sum_sq") + pack_string("mean")
    model_id_input += struct.pack("<Q", 1) + struct.pack("<i", 3)
    model_id_input += pack_string("1")
    model_id_input += struct.pack("<Q", 0)
    model_id_input_path = temp / "model-id-input.bin"
    model_id_input_path.write_bytes(model_id_input)
    expected_model_id = subprocess.run([str(hash_helper), str(model_id_input_path)],
                                       check=True, capture_output=True, text=True).stdout.strip()
    forms = [";;; -*- lexical-binding: t; -*-",
             "(require 'nl-llm-quantize-options)"]
    for index in range(24):
        model = temp / f"model-{index:02d}.gguf"
        meta = temp / f"model-{index:02d}.meta"
        dims = int((temp / f"model-{index:02d}.ndims").read_text())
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
         (unless (= (nl-llm-quantize-gguf-effective-dimensions
                     (plist-get (car (plist-get directory :tensors)) :dimensions))
                    {dims})
           (error "GGUF effective dimensions case {index}"))
         (unless (= joined direct)
           (error "GGUF model ID composition case {index}: got=%016x expected=%016x"
                  joined direct)))''')
    forms.append('(princ "MODEL METADATA PASS cases=24 reference=gguf_get_meta_data model-id-composition=24\\n")')
    forms.append(f'''(let* ((directory (nl-llm-quantize-read-gguf-directory
                     {json.dumps(str(temp / "model-01.gguf"))}))
              (matrix (list :format 'gguf
                            :entries (list (cons "blk.1.weight"
                                                 (list :sums [2.0 4.0] :counts [2]
                                                       :activations [6.0 8.0]
                                                       :stats [0.25 0.5])))
                            :stats-schema '("sum_sq" "mean")))
              (got (nl-llm-quantize-gguf-state-model-id
                    directory matrix '(:target-size 10000) '((3 . "1"))))
              (state-path {json.dumps(str(temp / "resume.bpw_state"))})
              (state (list :model-id got :records
                           (list (list :name "blk.1.weight" :choice 0
                                       :min-bpw 4.5 :max-bpw 4.5 :n-elements 160
                                       :candidates (list
                                                    (list :type 'q4_0 :bpw 4.5
                                                          :bytes 90 :error 0.5))))))
              (options (list :target-size 10000 :state-file state-path))
              (saved (nl-llm-quantize-save-state-file state state-path))
              (plan (nl-llm-quantize-target-plan-gguf-model
                     directory options matrix nil '((3 . "1"))))
              (derived-path (nl-llm-quantize-state-file-name
                             got "model 1/α" "llama" ""))
              (derived-saved
               (let ((default-directory {json.dumps(str(temp))}))
                 (nl-llm-quantize-save-state-file state derived-path)))
              (derived-plan
               (let ((default-directory {json.dumps(str(temp))}))
                 (nl-llm-quantize-target-plan-gguf-model
                  directory (list :target-size 10000 :state-file "")
                  matrix nil '((3 . "1"))))))
         (unless (= got #x{expected_model_id})
           (error "GGUF composite model ID: got=%016x expected=%s"
                  got "{expected_model_id}"))
         (unless (and (equal saved state-path)
                      (eq (plist-get plan :state-load-status) 'loaded)
                      (= (length (plist-get plan :target-selections)) 2)
                      (equal derived-saved derived-path)
                      (equal (plist-get derived-plan :state-file) derived-path)
                      (eq (plist-get derived-plan :state-load-status) 'loaded)
                      (= (length (plist-get derived-plan :target-selections)) 2))
           (error "GGUF checkpoint load/planner integration: %S" plan)))''')
    forms.append('(princ "GGUF COMPOSITE MODEL ID AND LOAD PASS cases=1 reference=b13726\\n")')
    forms.append(f'''(let* ((directory (nl-llm-quantize-read-gguf-directory
                     {json.dumps(str(temp / "model-01.gguf"))}))
              (matrix (list :format 'gguf
                            :entries (list
                                      (cons "blk.1.weight"
                                            (list :sums (make-vector 32 1.0)
                                                  :counts [1])))))
              (state-path {json.dumps(str(temp / "interrupt.bpw_state"))})
              (_remove-existing (when (file-exists-p state-path)
                                  (delete-file state-path)))
              (expected-id (nl-llm-quantize-gguf-state-model-id
                            directory matrix '(:target-size 10000) nil))
              (partial-state
               (list :model-id expected-id :records
                     (list (list :name "blk.1.weight" :choice 0
                                 :min-bpw 4.5 :max-bpw 4.5 :n-elements 160
                                 :candidates
                                 (list (list :type 'q4_0 :bpw 4.5
                                             :bytes 90 :error 0.5))))))
              (seeded (nl-llm-quantize-save-state-file partial-state state-path))
              (options (list :target-size 10000 :state-file state-path
                             :target-interrupt-check (lambda () t)))
              (interrupted
               (condition-case nil
                   (progn (nl-llm-quantize-target-plan-gguf-model
                           directory options matrix) nil)
                 (quit t)))
              (loaded (nl-llm-quantize-load-state-file
                       state-path expected-id nil))
              (resume-options (list :target-size 10000 :state-file state-path))
              (resumed (nl-llm-quantize-target-plan-gguf-model
                        directory resume-options matrix)))
         (unless (and (equal seeded state-path) interrupted
                      (eq (plist-get loaded :status) 'loaded)
                      (= (length (plist-get (plist-get loaded :state) :records)) 2)
                      (eq (plist-get resumed :state-load-status) 'loaded)
                      (= (length (plist-get resumed :target-selections)) 2))
           (error "Target checkpoint interrupt/resume: interrupted=%S loaded=%S resumed=%S"
                  interrupted loaded resumed)))''')
    forms.append('(princ "GGUF INTERRUPT CHECKPOINT RESUME PASS cases=1\\n")')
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
