;;; convert-granite4-gguf-test.el --- Granite4 metadata parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-granite)

(let* ((path (or (getenv "CONVERT_GRANITE4_GGUF_CASES")
                 "/tmp/convert-granite4-gguf-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-granite4-vision-gguf-operations
                        (gethash "hparams" case) (gethash "config" case)
                        (nl-llm-convert-granite4-projector-state
                         (gethash "config" case)))
                     (error (list :error
                                  (replace-regexp-in-string
                                   "[‘’]" "'" (error-message-string err))))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (operations (mapcar (lambda (operation)
                                 (cons (car operation) (cdr operation)))
                               (gethash "operations" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Granite4 metadata case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((actual-operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       actual)))
          (unless (equal actual-operations operations)
            (error "Granite4 metadata case %s expected %S, got %S"
                   (gethash "label" case) operations actual-operations)))))
    (setq count (1+ count)))
  (princ (format "Granite4 vision metadata parity: %d cases passed\n" count)))

;;; convert-granite4-gguf-test.el ends here
