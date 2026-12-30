;;; convert-rugpt3xl-test.el --- RuGPT3XL QKV parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gpt2)

(let* ((path (or (getenv "CONVERT_RUGPT3XL_CASES")
                 "/tmp/convert-rugpt3xl-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((events
            (mapcar (lambda (event)
                      (let ((bid (gethash "bid" event)))
                        (list :name (gethash "name" event)
                              :data (gethash "data" event)
                              :bid (if (eq bid :null) nil bid))))
                    (gethash "events" case)))
           (actual (condition-case err
                       (nl-llm-convert-rugpt3xl-modify-sequence
                        events (gethash "block_count" case))
                     (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (outputs (mapcar (lambda (item) (cons (car item) (cadr item)))
                            (gethash "outputs" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "RuGPT3XL case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :outputs)
                     (equal (cadr actual) outputs))
          (error "RuGPT3XL case %s expected %S, got %S"
                 (gethash "label" case) outputs actual))))
    (setq count (1+ count)))
  (princ (format "RuGPT3XL QKV fusion parity: %d cases passed\n" count)))

;;; convert-rugpt3xl-test.el ends here
