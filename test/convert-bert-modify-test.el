;;; convert-bert-modify-test.el --- BERT modify_tensors parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BERT_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((outputs
            (nl-llm-convert-bert-modify-tensor-step
             (gethash "tensor_name" case)
             (gethash "data" case)
             nil
             (if (eq (gethash "labels_truthy" case) t) t nil)
             (lambda (name data _block-id) (list (list name data)))))
           (expected
            (mapcar (lambda (output)
                      (list (gethash "name" output) (gethash "data" output)))
                    (gethash "expected_outputs" case))))
      (unless (equal outputs expected)
        (error "BERT modify_tensors mismatch in %s: %S != %S"
               (gethash "name" case) outputs expected))
      (setq count (1+ count))))
  (princ (format "BERT modify_tensors parity: %d cases\n" count)))
;;; convert-bert-modify-test.el ends here
