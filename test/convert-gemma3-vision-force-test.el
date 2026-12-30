;;; convert-gemma3-vision-force-test.el --- Gemma3 vision quant parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3_VISION_FORCE_CASES")
                 "/tmp/convert-gemma3-vision-force-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-gemma3-vision-force-quant
                    (gethash "name" case) (gethash "new_name" case)
                    (gethash "bid" case) (gethash "n_dims" case)
                    "MMPROJ" (gethash "fp8_preserved" case)
                    (gethash "fp8_dequantized" case)
                    (gethash "fp8_as_q8" case)))
           (expected (gethash "expected" case)))
      (when (eq expected :false) (setq expected :false))
      (unless (equal actual expected)
        (error "Gemma3 vision force case %s expected %S, got %S"
               count expected actual)))
    (setq count (1+ count)))
  (princ (format "Gemma3 vision force parity: %d cases passed\n" count)))

;;; convert-gemma3-vision-force-test.el ends here
