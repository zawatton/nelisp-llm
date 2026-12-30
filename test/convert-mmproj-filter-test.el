;;; convert-mmproj-filter-test.el --- Mmproj tensor filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MMPROJ_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-mmproj-filter-tensor-name (gethash "input" case)))
          (expected (gethash "expected" case)))
      (unless (if (eq expected :null) (null actual) (equal actual expected))
        (error "Mmproj filter mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Mmproj filter parity: %d cases\n" count)))

;;; convert-mmproj-filter-test.el ends here
