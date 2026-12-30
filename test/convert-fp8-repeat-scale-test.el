;;; convert-fp8-repeat-scale-test.el --- FP8 scale repeat parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_REPEAT_SCALE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-fp8-repeat-scale
                   (gethash "values" case) (gethash "repeats" case)))
          (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "FP8 scale repeat mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 scale repeat parity: %d cases\n" count)))
;;; convert-fp8-repeat-scale-test.el ends here
