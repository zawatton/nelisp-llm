;;; convert-fp8-scale-test.el --- FP8 scale lookup parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_FP8_SCALE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((tensors (make-hash-table :test 'equal))
           (expected (gethash "expected" case)))
      (dolist (name (gethash "tensors" case)) (puthash name t tensors))
      (unless (eq (nl-llm-convert-has-fp8-source-scale-p (gethash "weight" case) tensors)
                  (if (eq expected :false) nil t))
        (error "FP8 scale lookup mismatch in %s" (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "FP8 source-scale parity: %d cases\n" count)))

;;; convert-fp8-scale-test.el ends here
