;;; convert-gemma2-vocab-test.el --- Gemma2 vocab parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA2_VOCAB_CASES")
                 "/tmp/convert-gemma2-vocab-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (mapcar (lambda (operation)
                      (cons (symbol-name (car operation)) (cdr operation)))
                    (nl-llm-convert-gemma2-vocab-operations)))
           (expected (gethash "operations" (gethash "expected" case))))
      (unless (equal actual expected)
        (error "Gemma2 vocab case %s: expected %S, got %S"
               (gethash "label" case) expected actual))
      (setq count (1+ count))))
  (princ (format "Gemma2 vocab parity: %d cases passed\n" count)))

;;; convert-gemma2-vocab-test.el ends here
