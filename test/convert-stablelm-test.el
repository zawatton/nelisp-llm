;;; convert-stablelm-test.el --- StableLM parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'json)
(require 'nl-llm-convert-stablelm)

(let* ((path (or (getenv "CONVERT_STABLELM_CASES")
                 "/tmp/convert-stablelm-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (list :operations
                      (nl-llm-convert-stablelm-gguf-operations
                       (gethash "hparams" case)
                       (gethash "rope_parameters" case)
                       (gethash "block_count" case)
                       (gethash "file_type" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-operations (gethash "operations" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "StableLM case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (and (eq (car actual) :operations)
                       (equal operations expected-operations))
            (error "StableLM case %s: expected %S, got %S"
                   (gethash "label" case) expected-operations operations))))
      (setq count (1+ count))))
  (princ (format "StableLM parameter parity: %d cases\n" count)))

;;; convert-stablelm-test.el ends here
