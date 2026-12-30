;;; convert-fp8-merged-expert-name-test.el --- FP8 expert canonicalization -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_MERGED_EXPERT_NAME_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-fp8-merged-expert-name (gethash "name" case))))
      (unless (equal actual (gethash "expected" case))
        (error "FP8 merged expert-name mismatch in %s: %S != %S"
               (gethash "label" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "FP8 merged expert-name parity: %d cases\n" count)))
;;; convert-fp8-merged-expert-name-test.el ends here
