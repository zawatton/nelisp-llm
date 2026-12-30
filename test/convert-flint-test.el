;;; convert-flint-test.el --- Flint parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'json)
(require 'nl-llm-convert-flint)

(let* ((path (or (getenv "CONVERT_FLINT_CASES")
                 "/tmp/convert-flint-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((parent
            (mapcar (lambda (operation)
                      (cons (intern (car operation)) (cdr operation)))
                    (gethash "parent_operations" case)))
           (actual
            (condition-case err
                (list :operations
                      (nl-llm-convert-flint-gguf-operations
                       parent (gethash "hparams" case)
                       (gethash "block_count" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-operations (gethash "operations" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Flint case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (and (eq (car actual) :operations)
                       (equal operations expected-operations))
            (error "Flint case %s: expected %S, got %S"
                   (gethash "label" case) expected-operations operations))))
      (setq count (1+ count))))
  (princ (format "Flint parameter parity: %d cases\n" count)))

;;; convert-flint-test.el ends here
