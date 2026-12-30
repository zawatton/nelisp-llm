;;; convert-granite-filter-test.el --- Granite filtering parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-granite)

(let* ((path (or (getenv "CONVERT_GRANITE_FILTER_CASES")
                 "/tmp/convert-granite-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-granite-filter-tensor-name
                    (gethash "name" case)))
           (expected (gethash "expected" case))
           (kept (gethash "kept" expected)))
      (unless (and (eq (if actual t :false) kept)
                   (equal actual
                          (let ((expected-name (gethash "name" expected)))
                            (if (eq expected-name :null) nil expected-name))))
        (error "Granite filter case %s expected %S, got %S"
               (gethash "label" case) expected actual)))
    (let* ((name (gethash "name" case))
           (actual (nl-llm-convert-granite-swa-filter-tensor-name name))
           (expected (gethash "swa_expected" case))
           (kept (gethash "kept" expected))
           (expected-name (gethash "name" expected)))
      (unless (and (eq (if actual t :false) kept)
                   (equal actual (if (eq expected-name :null) nil expected-name)))
        (error "GraniteSWA filter case %s expected %S, got %S"
               (gethash "label" case) expected actual)))
    (let* ((name (gethash "name" case))
           (actual (nl-llm-convert-granite4-vision-filter-tensor-name name))
           (expected (gethash "vision_expected" case))
           (kept (gethash "kept" expected))
           (expected-name (gethash "name" expected)))
      (unless (and (eq (if actual t :false) kept)
                   (equal actual (if (eq expected-name :null) nil expected-name)))
        (error "Granite4 vision filter case %s expected %S, got %S"
               (gethash "label" case) expected actual)))
    (setq count (1+ count)))
  (princ (format "Granite, GraniteSWA and Granite4 tensor filter parity: %d cases passed\n" count)))

;;; convert-granite-filter-test.el ends here
