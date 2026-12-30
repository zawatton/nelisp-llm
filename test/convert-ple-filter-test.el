;;; convert-ple-filter-test.el --- PLE tensor filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_PLE_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (actual (nl-llm-convert-include-ple-tensor
                    (gethash "tensor_name" case)
                    (if (eq (gethash "ple_only" case) :false) nil t)
                    (if (eq (gethash "has_ple" case) :false) nil t))))
      (unless (equal actual expected)
        (error "PLE filter mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase PLE filter parity: %d cases\n" count)))

;;; convert-ple-filter-test.el ends here
