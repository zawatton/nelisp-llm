;;; convert-gemma4-unified-mmproj-modify-test.el --- Unified tensor parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_UNIFIED_MMPROJ_MODIFY_CASES")
                 "/tmp/convert-gemma4-unified-mmproj-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-gemma4-unified-mmproj-modify-step
                        (gethash "name" case) (gethash "data" case)
                        (gethash "vision_hparams" case))
                     (error (list :error
                                  (replace-regexp-in-string
                                   "[‘’]" "'" (error-message-string err))))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (outputs (mapcar (lambda (item) (cons (car item) (cadr item)))
                            (gethash "outputs" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 Unified mmproj modify case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :outputs) (equal (cadr actual) outputs))
          (error "Gemma4 Unified mmproj modify case %s expected %S, got %S"
                 (gethash "label" case) outputs actual))))
    (setq count (1+ count)))
  (princ (format "Gemma4 Unified mmproj modification parity: %d cases passed\n" count)))

;;; convert-gemma4-unified-mmproj-modify-test.el ends here
