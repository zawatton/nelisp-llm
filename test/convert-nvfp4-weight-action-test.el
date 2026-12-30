;;; convert-nvfp4-weight-action-test.el --- NVFP4 source weight decisions -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_WEIGHT_ACTION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let ((actual
           (nl-llm-convert-nvfp4-weight-action
            (gethash "name" case) (gethash "dtype" case)
            (gethash "weight_shape" case) (gethash "scale_shape" case)
            (eq t (gethash "scale2" case)))))
      (unless (equal actual (gethash "expected" case))
        (error "NVFP4 weight action mismatch in %s: %S != %S"
               (gethash "label" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "NVFP4 weight action parity: %d cases\n" count)))
;;; convert-nvfp4-weight-action-test.el ends here
