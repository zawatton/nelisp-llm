;;; convert-gemma-filter-test.el --- Gemma filter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA_FILTER_CASES")
                 "/tmp/convert-gemma-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (actual (nl-llm-convert-gemma-filter-tensor-name name))
           (expected (gethash "expected" case))
           (keep (gethash "keep" expected)))
      (if (eq keep :false)
          (unless (null actual)
            (error "Gemma filter case %s: expected dropped, got %S" name actual))
        (unless (equal actual (gethash "name" expected))
          (error "Gemma filter case %s: expected %S, got %S"
                 name (gethash "name" expected) actual)))
      (setq count (1+ count))))
  (princ (format "Gemma filter parity: %d cases passed\n" count)))

;;; convert-gemma-filter-test.el ends here
