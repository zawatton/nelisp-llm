;;; convert-januspro-aligner-test.el --- Janus-Pro aligner parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-januspro)

(let* ((path (or (getenv "CONVERT_JANUSPRO_ALIGNER_CASES")
                 "/tmp/convert-januspro-aligner-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((sentinel (make-symbol "tensor"))
           (actual
            (condition-case err
                (list :mapped
                      (mapcar (lambda (pair)
                                (list (car pair) (eq (cadr pair) sentinel)))
                              (nl-llm-convert-januspro-map-aligner-tensor
                               sentinel (gethash "name" case))))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-mapped (gethash "mapped" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Janus-Pro aligner case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car actual) :mapped)
                     (equal (cadr actual) expected-mapped))
          (error "Janus-Pro aligner case %s: expected %S, got %S"
                 (gethash "label" case) expected-mapped actual)))
      (setq count (1+ count))))
  (princ (format "Janus-Pro aligner parity: %d cases\n" count)))

;;; convert-januspro-aligner-test.el ends here
