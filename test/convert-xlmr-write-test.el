;;; convert-xlmr-write-test.el --- XLM-RoBERTa write parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_XLMR_WRITE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-xlmr-write-operations (gethash "names" case)))
           (result (mapcar (lambda (operation)
                             (append (list (car operation) (symbol-name (cadr operation)))
                                     (cddr operation)))
                           operations))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "XLM-RoBERTa write mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa write parity: %d cases\n" count)))
;;; convert-xlmr-write-test.el ends here
