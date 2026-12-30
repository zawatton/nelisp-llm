;;; convert-xlmr-set-type-test.el --- XLM-RoBERTa set_type parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_XLMR_SET_TYPE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-xlmr-set-type-operations
                        (gethash "names" case)))
           (result (mapcar (lambda (operation)
                             (cons (car operation)
                                   (cons (symbol-name (cadr operation)) (cddr operation))))
                           operations))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "XLM-RoBERTa set_type mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa set_type parity: %d cases\n" count)))
;;; convert-xlmr-set-type-test.el ends here
