;;; convert-distilbert-filter-test.el --- DistilBERT filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_DISTILBERT_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "tensor_name" case))
           (generator (gethash "generator" case))
           (filtered (nl-llm-convert-distilbert-filter-tensor-name name))
           (result (when filtered (list filtered generator)))
           (expected (gethash "expected" case)))
      (unless (if (eq expected :null) (null result) (equal result expected))
        (error "DistilBERT filter mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "DistilBERT tensor-filter parity: %d cases\n" count)))
;;; convert-distilbert-filter-test.el ends here
