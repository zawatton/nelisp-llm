;;; convert-jamba-prepare-test.el --- Jamba prepare parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jamba)

(let* ((path (or (getenv "CONVERT_JAMBA_PREPARE_CASES")
                 "/tmp/convert-jamba-prepare-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((buckets (gethash "buckets" case))
           (experts (if (or (null buckets) (eq buckets :null)) buckets
                      (mapcar (lambda (names)
                                (mapcar (lambda (name) (cons name t)) names))
                              buckets)))
           (actual
            (condition-case err
                (progn (nl-llm-convert-jamba-prepare-expert-state experts)
                       '(:ok t))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Jamba prepare case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (equal actual '(:ok t))
          (error "Jamba prepare case %s: expected success, got %S"
                 (gethash "label" case) actual)))
      (setq count (1+ count))))
  (princ (format "Jamba prepare parity: %d cases\n" count)))

;;; convert-jamba-prepare-test.el ends here
