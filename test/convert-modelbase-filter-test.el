;;; convert-modelbase-filter-test.el --- ModelBase filter parity -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_MODELBASE_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-modelbase-filter-tensor-name
                   (gethash "name" case))))
      (unless (equal actual (gethash "expected" case))
        (error "ModelBase.filter_tensors mismatch for %S: %S / %S"
               (gethash "name" case) actual (gethash "expected" case))))
    (setq count (1+ count)))
  (princ (format "ModelBase.filter_tensors parity: %d cases\n" count)))
;;; convert-modelbase-filter-test.el ends here
