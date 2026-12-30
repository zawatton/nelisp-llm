;;; convert-gemma3n-norm-test.el --- Gemma3n norm shift parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3N_NORM_CASES")
                 "/tmp/convert-gemma3n-norm-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-gemma3n-norm-shift (gethash "name" case)))
          (expected (gethash "expected" case)))
      (unless (= actual expected)
        (error "Gemma3n norm-shift case %s expected %S, got %S"
               count expected actual)))
    (setq count (1+ count)))
  (princ (format "Gemma3n norm-shift parity: %d cases passed\n" count)))

;;; convert-gemma3n-norm-test.el ends here
