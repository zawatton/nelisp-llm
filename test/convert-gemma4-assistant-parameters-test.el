;;; convert-gemma4-assistant-parameters-test.el --- Gemma4 assistant parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_ASSISTANT_PARAMETERS_CASES")
                 "/tmp/convert-gemma4-assistant-parameters-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (actual (condition-case err
                       (list :calls
                             (nl-llm-convert-gemma4-assistant-gguf-operations
                              (gethash "hparams" case) (gethash "block_count" case)))
                     (error (list :error
                                  (replace-regexp-in-string
                                   "[‘’]" "'" (error-message-string err))))))
           (calls (mapcar (lambda (call) (cons (intern (car call)) (cdr call)))
                          (gethash "calls" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 assistant parameters case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :calls) (equal (cadr actual) calls))
          (error "Gemma4 assistant parameters case %s expected %S, got %S"
                 (gethash "label" case) calls actual))))
    (setq count (1+ count)))
  (princ (format "Gemma4 assistant parameter parity: %d cases passed\n" count)))

;;; convert-gemma4-assistant-parameters-test.el ends here
