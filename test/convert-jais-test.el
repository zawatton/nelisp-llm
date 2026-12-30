;;; convert-jais-test.el --- Jais parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_CASES") "/tmp/convert-jais-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (list :operations
                      (nl-llm-convert-jais-gguf-operations
                       (gethash "hparams" case)
                       (gethash "block_count" case)
                       (gethash "file_type" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-operations (gethash "operations" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Jais case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (and (eq (car actual) :operations)
                       (equal operations expected-operations))
            (error "Jais case %s: expected %S, got %S"
                   (gethash "label" case) expected-operations operations))))
      (setq count (1+ count))))
  (princ (format "Jais parameter parity: %d cases\n" count)))

;;; convert-jais-test.el ends here
