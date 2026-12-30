;;; convert-gemma4-norm-test.el --- Gemma4 norm-shift parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_NORM_CASES")
                 "/tmp/convert-gemma4-norm-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-gemma4-norm-shift (gethash "name" case)))
          (expected (gethash "expected" case)))
      (unless (= actual expected)
        (error "Gemma4 norm-shift case %s expected %S, got %S" count expected actual)))
    (setq count (1+ count)))
  (princ (format "Gemma4 norm-shift parity: %d cases passed\n" count)))

;;; convert-gemma4-norm-test.el ends here
