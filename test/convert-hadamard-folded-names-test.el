;;; convert-hadamard-folded-names-test.el --- Hadamard manifest name parity -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_HADAMARD_FOLDED_NAMES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((cached-present (not (eq (gethash "has_cache" case) :false)))
           (cached (gethash "cached" case))
           (manifest (gethash "manifest" case))
           (actual (nl-llm-convert-hadamard-folded-names
                    (unless (eq manifest :null) manifest)
                    cached cached-present))
           (expected (gethash "expected" case)))
      (unless (equal (sort (copy-sequence actual) #'string<) expected)
        (error "Hadamard folded-name mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Hadamard folded-name parity: %d cases\n" count)))
;;; convert-hadamard-folded-names-test.el ends here
