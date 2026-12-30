;;; convert-fp8-scale-target-types-test.el --- FP8 scale target type parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_SCALE_TARGET_TYPES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let ((actual (if (nl-llm-convert-fp8-scale-target-types-supported-p
                       (gethash "types" case))
                      t :false)))
      (unless (eq actual (gethash "expected" case))
        (error "FP8 scale target-type mismatch in %s: %S != %S"
               (gethash "label" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "FP8 scale target-type parity: %d cases\n" count)))
;;; convert-fp8-scale-target-types-test.el ends here
