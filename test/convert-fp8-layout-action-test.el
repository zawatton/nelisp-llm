;;; convert-fp8-layout-action-test.el --- FP8 layout action parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_LAYOUT_ACTION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-fp8-scale-layout-action
                   (gethash "weight_name" case) (gethash "scale_name" case)
                   (gethash "weight" case) (gethash "scale" case)
                   (eq (gethash "unsupported" case) t)
                   (gethash "method" case) (eq (gethash "compressed" case) t)))
          (expected-value (gethash "expected" case))
          (expected (cond ((equal expected-value "accept") :accept)
                          ((equal expected-value "skip") :skip)
                          (t expected-value))))
      (unless (equal actual expected)
        (error "FP8 scale layout action mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 scale layout action parity: %d cases\n" count)))
;;; convert-fp8-layout-action-test.el ends here
