;;; convert-bert-seq-filter-test.el --- BERT classifier filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BERT_SEQ_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((result (nl-llm-convert-bert-sequence-classification-filter
                    (gethash "tensor_name" case) (gethash "generator" case)))
           (expected (gethash "expected" case)))
      (unless (if (eq expected :null) (null result) (equal result expected))
        (error "BERT sequence filter mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "BERT sequence-classifier filter parity: %d cases\n" count)))
;;; convert-bert-seq-filter-test.el ends here
