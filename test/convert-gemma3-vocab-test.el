;;; convert-gemma3-vocab-test.el --- Gemma3 vocab/norm parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3_VOCAB_CASES")
                 "/tmp/convert-gemma3-vocab-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((present (gethash "tokenizer_model_present" case))
           (operations
            (mapcar (lambda (operation)
                      (cons (symbol-name (car operation)) (cdr operation)))
                    (nl-llm-convert-gemma3-vocab-operations present)))
           (expected (gethash "expected" case)))
      (unless (and (equal operations (gethash "vocab_operations" expected))
                   (equal (nl-llm-convert-gemma3-norm-shift (gethash "name" case))
                          (gethash "norm_shift" expected)))
        (error "Gemma3 vocab/norm case %s: expected %S, got %S/%S"
               (gethash "label" case) expected operations
               (nl-llm-convert-gemma3-norm-shift (gethash "name" case))))
      (setq count (1+ count))))
  (princ (format "Gemma3 vocab/norm parity: %d cases passed\n" count)))

;;; convert-gemma3-vocab-test.el ends here
