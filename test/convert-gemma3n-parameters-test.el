;;; convert-gemma3n-parameters-test.el --- Gemma3n parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3N_PARAMETERS_CASES")
                 "/tmp/convert-gemma3n-parameters-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (actual
            (condition-case err
                (list :calls
                      (nl-llm-convert-gemma3n-gguf-operations
                       (gethash "hparams" case) (gethash "block_count" case)
                       (gethash "rope_parameters" case) (gethash "file_type" case)))
              (error (list :error (error-message-string err)))))
           (calls (mapcar (lambda (call)
                            (cons (intern (car call)) (cdr call)))
                          (gethash "calls" expected))))
      (unless (and (eq (car-safe actual) :calls)
                   (equal (cadr actual) calls))
        (error "Gemma3n parameters case %s expected %S, got %S"
               (gethash "label" case) expected actual)))
    (setq count (1+ count)))
  (princ (format "Gemma3n parameter parity: %d cases passed\n" count)))

;;; convert-gemma3n-parameters-test.el ends here
