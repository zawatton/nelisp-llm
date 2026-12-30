;;; convert-jais-filter-test.el --- Jais filter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_FILTER_CASES")
                 "/tmp/convert-jais-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (actual (nl-llm-convert-jais-filter-tensor-name name))
           (expected (gethash "expected" case))
           (keep (gethash "keep" expected)))
      (if (eq keep :false)
          (unless (null actual)
            (error "Jais filter case %s: expected dropped, got %S" name actual))
        (unless (equal actual (gethash "name" expected))
          (error "Jais filter case %s: expected %S, got %S"
                 name (gethash "name" expected) actual)))
      (setq count (1+ count))))
  (princ (format "Jais filter parity: %d cases passed\n" count)))

;;; convert-jais-filter-test.el ends here
