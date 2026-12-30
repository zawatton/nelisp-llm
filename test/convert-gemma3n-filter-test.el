;;; convert-gemma3n-filter-test.el --- Gemma3n filter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3N_FILTER_CASES")
                 "/tmp/convert-gemma3n-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-gemma3n-filter-tensor-name
                   (gethash "name" case)))
          (expected (gethash "expected" case)))
      (when (eq expected :null) (setq expected nil))
      (unless (equal actual expected)
        (error "Gemma3n filter case %s expected %S, got %S"
               count expected actual)))
    (setq count (1+ count)))
  (princ (format "Gemma3n filter parity: %d cases passed\n" count)))

;;; convert-gemma3n-filter-test.el ends here
