;;; convert-bert-filter-test.el --- BERT tensor filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BERT_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-bert-filter-tensor-name
                    (gethash "tensor_name" case)))
           (expected (gethash "expected_name" case)))
      (unless (equal actual (unless (eq expected :null) expected))
        (error "BERT filter mismatch in %s for %s: %S != %S"
               (gethash "name" case) (gethash "tensor_name" case)
               actual expected))
      (setq count (1+ count))))
  (princ (format "BERT tensor filter parity: %d cases\n" count)))
;;; convert-bert-filter-test.el ends here
