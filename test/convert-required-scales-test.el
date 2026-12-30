;;; convert-required-scales-test.el --- final quantized scale parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_REQUIRED_SCALES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let* ((records (apply #'append (gethash "shards" case)))
           (result (nl-llm-convert-validate-required-scales
                    records (eq t (gethash "ple_only" case)))))
      (unless (equal result (gethash "expected" case))
        (error "Required scale validation mismatch in %s: %S != %S"
               (gethash "label" case) result (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "Required scale validation parity: %d cases\n" count)))
;;; convert-required-scales-test.el ends here
