;;; convert-modernbert-decision-filter-test.el --- decision filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((name (nl-llm-convert-modernbert-decision-filter-tensor-name
                  (gethash "tensor_name" case)))
           (result (if name (list name (gethash "generator" case)) nil))
           (expected (let ((value (gethash "expected" case)))
                       (if (eq value :null) nil value))))
      (unless (equal result expected)
        (error "ModernBERT decision filter mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision filter parity: %d cases\n" count)))
;;; convert-modernbert-decision-filter-test.el ends here
