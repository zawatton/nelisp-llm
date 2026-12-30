;;; convert-bailingmoe3-filter-test.el --- BailingMoeV3 filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((main (gethash "main" case))
           (name (nl-llm-convert-bailingmoe3-filter-name
                  (gethash "tensor" case) (unless (eq main :null) main)
                  (gethash "no_mtp" case) (gethash "mtp_only" case)))
           (expected (gethash "expected" case)))
      (unless (equal name (unless (eq expected :null) expected))
        (error "BailingMoeV3 filter mismatch in %s: %S != %S"
               (gethash "name" case) name expected))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 filter parity: %d cases\n" count)))
;;; convert-bailingmoe3-filter-test.el ends here
