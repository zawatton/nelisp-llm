;;; convert-fp8-scale-output-name-test.el --- FP8 output scale names -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_SCALE_OUTPUT_NAME_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-fp8-scale-output-name
                   (gethash "new_name" case) (gethash "suffix" case)))
          (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "FP8 output scale name mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 output-scale name parity: %d cases\n" count)))
;;; convert-fp8-scale-output-name-test.el ends here
