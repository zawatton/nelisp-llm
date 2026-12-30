;;; convert-modernbert-decision-modify-test.el --- decision modify parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((outputs
            (nl-llm-convert-modernbert-decision-modify-tensor-step
             (gethash "tensor_name" case) (gethash "data" case)
             (gethash "bid" case) (gethash "block_count" case)
             (gethash "head_layers" case)
             (lambda (name data _block-id) (list (list name data)))))
           (expected
            (mapcar (lambda (output) (list (car output) (cadr output)))
                    (gethash "expected_outputs" case))))
      (unless (equal outputs expected)
        (error "ModernBERT decision modify mismatch in %s: %S != %S"
               (gethash "name" case) outputs expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision modify_tensors parity: %d cases\n" count)))
;;; convert-modernbert-decision-modify-test.el ends here
