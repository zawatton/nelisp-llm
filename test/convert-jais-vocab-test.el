;;; convert-jais-vocab-test.el --- Jais vocab parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_VOCAB_CASES")
                 "/tmp/convert-jais-vocab-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((actual
           (mapcar (lambda (operation)
                     (cons (symbol-name (car operation)) (cdr operation)))
                   (nl-llm-convert-jais-vocab-operations)))
          (expected (gethash "operations" (gethash "expected" case))))
      (unless (equal actual expected)
        (error "Jais vocab case %s: expected %S, got %S"
               (gethash "label" case) expected actual))
      (setq count (1+ count))))
  (princ (format "Jais vocab parity: %d cases passed\n" count)))

;;; convert-jais-vocab-test.el ends here
