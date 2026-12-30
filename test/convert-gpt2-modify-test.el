;;; convert-gpt2-modify-test.el --- GPT-2 tensor parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gpt2)

(let* ((path (or (getenv "CONVERT_GPT2_MODIFY_CASES")
                 "/tmp/convert-gpt2-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-gpt2-modify-step
                        (gethash "name" case) (gethash "data" case))
                     (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (outputs (mapcar (lambda (item) (cons (car item) (cadr item)))
                            (gethash "outputs" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "GPT-2 modify case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :outputs)
                     (equal (cadr actual) outputs))
          (error "GPT-2 modify case %s expected %S, got %S"
                 (gethash "label" case) outputs actual))))
    (setq count (1+ count)))
  (princ (format "GPT-2 tensor modification parity: %d cases passed\n" count)))

;;; convert-gpt2-modify-test.el ends here
