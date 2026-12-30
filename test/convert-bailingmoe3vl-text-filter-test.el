;;; convert-bailingmoe3vl-text-filter-test.el --- BailingMoeV3VL text filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_TEXT_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((main (gethash "main" case))
           (actual (nl-llm-convert-bailingmoe3vl-text-filter-name
                    (gethash "tensor" case) (unless (eq main :null) main)
                    (gethash "no_mtp" case) (gethash "mtp_only" case)))
           (expected (gethash "expected" case)))
      (unless (equal actual (unless (eq expected :null) expected))
        (error "BailingMoeV3VL text filter mismatch in %s" (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL text filter parity: %d cases\n" count)))

;;; convert-bailingmoe3vl-text-filter-test.el ends here
