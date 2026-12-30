;;; convert-fp8-preserve-test.el --- FP8 preservation parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_PRESERVE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-fp8-can-preserve-p
                    (gethash "names" case) (gethash "types" case)))
           (expected (gethash "expected" case)))
      (unless (eq (if actual t :false) (if (and expected (not (eq expected :false))) t :false))
        (error "FP8 preserve decision mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 preserve-decision parity: %d cases\n" count)))
;;; convert-fp8-preserve-test.el ends here
