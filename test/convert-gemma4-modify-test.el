;;; convert-gemma4-modify-test.el --- Gemma4 tensor modification parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_MODIFY_CASES")
                 "/tmp/convert-gemma4-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((mapping (make-hash-table :test 'equal))
           (name (gethash "name" case))
           (bid (gethash "bid" case))
           (data (gethash "data" case))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (puthash name (cons nil name) mapping)
      (let ((actual
             (condition-case err
                 (nl-llm-convert-gemma4-modify-step
                  name data (nl-llm-convert-tensor-map--make :mapping mapping) bid)
               (error (list :error (error-message-string err))))))
        (if expected-error
            (unless (equal actual (list :error expected-error))
              (error "Gemma4 modify case %s expected error %S, got %S"
                     (gethash "label" case) expected-error actual))
          (let ((outputs (mapcar (lambda (output) (list (car output) (cdr output)))
                                 (plist-get actual :outputs))))
            (unless (equal outputs (gethash "outputs" expected))
              (error "Gemma4 modify case %s expected %S, got %S"
                     (gethash "label" case) (gethash "outputs" expected) outputs))))))
    (setq count (1+ count)))
  (princ (format "Gemma4 modify parity: %d cases passed\n" count)))

;;; convert-gemma4-modify-test.el ends here
