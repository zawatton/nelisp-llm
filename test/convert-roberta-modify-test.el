;;; convert-roberta-modify-test.el --- RoBERTa tensor slice parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_ROBERTA_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((offset (gethash "position_offset" case))
           (result (nl-llm-convert-roberta-modify-tensor-step
                    (gethash "tensor_name" case) (gethash "rows" case)
                    offset (lambda (name tensor _block) (list (list name tensor)))))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "RoBERTa modify mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "RoBERTa tensor-modification parity: %d cases\n" count)))
;;; convert-roberta-modify-test.el ends here
