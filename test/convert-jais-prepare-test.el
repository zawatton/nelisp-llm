;;; convert-jais-prepare-test.el --- Jais prepare parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_PREPARE_CASES")
                 "/tmp/convert-jais-prepare-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (mapcar (lambda (operation)
                      (cons (symbol-name (car operation)) (cdr operation)))
                    (nl-llm-convert-jais-prepare-operations
                     (gethash "max_alibi_bias" case))))
           (expected (gethash "operations" (gethash "expected" case))))
      (unless (equal actual expected)
        (error "Jais prepare case %s: expected %S, got %S"
               (gethash "label" case) expected actual))
      (setq count (1+ count))))
  (princ (format "Jais prepare parity: %d cases passed\n" count)))

;;; convert-jais-prepare-test.el ends here
