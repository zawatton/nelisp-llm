;;; convert-bailingmoe3vl-index-test.el --- VL config hoisting parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bailingmoe3vl-index-normalize (value)
  "Normalize nested hash tables in VALUE to sorted key/value lists."
  (if (hash-table-p value)
      (let (entries)
        (maphash (lambda (key item)
                   (push (cons key (convert-bailingmoe3vl-index-normalize item)) entries)) value)
        (sort entries (lambda (left right) (string< (car left) (car right)))))
    (if (listp value) (mapcar #'convert-bailingmoe3vl-index-normalize value) value)))

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_INDEX_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-bailingmoe3vl-index-hparams (gethash "hparams" case))))
      (unless (equal (convert-bailingmoe3vl-index-normalize actual)
                     (convert-bailingmoe3vl-index-normalize (gethash "expected_hparams" case)))
        (error "BailingMoeV3VL index config mismatch in %s: %S != %S"
               (gethash "name" case) actual (gethash "expected_hparams" case)))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL index config parity: %d cases\n" count)))
;;; convert-bailingmoe3vl-index-test.el ends here
