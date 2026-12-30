;;; convert-fp8-expert-input-value-test.el --- FP8 expert input value -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_EXPERT_INPUT_VALUE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-fp8-expert-input-scale-value
                   (gethash "values" case)))
          (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "FP8 expert input-scale value mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 expert input-scale value parity: %d cases\n" count)))
;;; convert-fp8-expert-input-value-test.el ends here
