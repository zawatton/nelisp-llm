;;; convert-gemma4-assistant-filter-test.el --- Gemma4 assistant filter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_ASSISTANT_FILTER_CASES")
                 "/tmp/convert-gemma4-assistant-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-gemma4-assistant-filter-tensor-name
                    (gethash "name" case)))
           (expected (gethash "expected" case)))
      (when (eq expected :null) (setq expected nil))
      (unless (equal actual expected)
        (error "Gemma4 assistant filter case %s expected %S, got %S"
               (gethash "label" case) expected actual)))
    (setq count (1+ count)))
  (princ (format "Gemma4 assistant filter parity: %d cases passed\n" count)))

;;; convert-gemma4-assistant-filter-test.el ends here
