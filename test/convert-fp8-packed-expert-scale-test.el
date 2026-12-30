;;; convert-fp8-packed-expert-scale-test.el --- FP8 packed expert scales -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_PACKED_EXPERT_SCALE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-fp8-packed-expert-scale-count
                   (gethash "shape" case) (gethash "mapped_type" case))))
      (unless (= actual (gethash "expected" case))
        (error "FP8 packed-expert scale count mismatch in %s: %S / %S"
               (gethash "name" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "FP8 packed-expert scale count parity: %d cases\n" count)))
;;; convert-fp8-packed-expert-scale-test.el ends here
