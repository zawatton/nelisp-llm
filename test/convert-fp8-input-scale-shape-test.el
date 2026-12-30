;;; convert-fp8-input-scale-shape-test.el --- FP8 scale shape parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_INPUT_SCALE_SHAPE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-fp8-input-scale-shape-error
                   (gethash "name" case) (gethash "shape" case))))
      (unless (equal actual (gethash "expected" case))
        (error "FP8 input-scale shape mismatch in %s: %S != %S"
               (gethash "label" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "FP8 input-scale shape parity: %d cases\n" count)))
;;; convert-fp8-input-scale-shape-test.el ends here
