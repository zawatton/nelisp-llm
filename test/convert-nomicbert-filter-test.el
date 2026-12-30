;;; convert-nomicbert-filter-test.el --- NomicBERT filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_NOMICBERT_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "tensor_name" case))
           (generator (gethash "generator" case))
           (filtered (nl-llm-convert-nomicbert-filter-tensor-name name))
           (result (when filtered (list filtered generator)))
           (expected (gethash "expected" case)))
      (unless (if (eq expected :null) (null result) (equal result expected))
        (error "NomicBERT filter mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "NomicBERT tensor-filter parity: %d cases\n" count)))
;;; convert-nomicbert-filter-test.el ends here
