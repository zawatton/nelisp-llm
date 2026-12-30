;;; convert-gemma4-dspark-parameters-test.el --- Gemma4 DSpark parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_DSPARK_PARAMETERS_CASES")
                 "/tmp/convert-gemma4-dspark-parameters-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (actual
            (condition-case err
                (list :calls
                      (nl-llm-convert-gemma4-dspark-gguf-operations
                       (gethash "hparams" case) (gethash "dflash_config" case)
                       (let ((names (make-hash-table :test 'equal)))
                         (dolist (name (gethash "model_tensor_names" case))
                           (puthash name t names))
                         names)))
              (error (list :error
                           (replace-regexp-in-string
                            "[‘’]" "'" (error-message-string err))))))
           (label (gethash "label" case))
           (calls (mapcar (lambda (call) (cons (intern (car call)) (cdr call)))
                          (gethash "calls" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 DSpark parameters case %s expected error %S, got %S"
                   label expected-error actual))
        (unless (and (eq (car-safe actual) :calls) (equal (cadr actual) calls))
          (error "Gemma4 DSpark parameters case %s expected %S, got %S"
                 label calls actual))))
    (setq count (1+ count)))
  (princ (format "Gemma4 DSpark parameters parity: %d cases passed\n" count)))

;;; convert-gemma4-dspark-parameters-test.el ends here
