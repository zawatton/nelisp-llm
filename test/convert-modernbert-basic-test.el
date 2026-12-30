;;; convert-modernbert-basic-test.el --- ModernBERT method parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_BASIC_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((action (gethash "action" case))
           (expected (gethash (if (equal action "vocab") "expected_operations" "expected") case))
           (result
            (if (equal action "vocab")
                (mapcar (lambda (operation)
                          (cons (symbol-name (car operation)) (cdr operation)))
                        (nl-llm-convert-modernbert-vocab-operations))
              (let ((name (nl-llm-convert-modernbert-filter-tensor-name
                           (gethash "tensor_name" case))))
                (when name (list name (gethash "generator" case)))))))
      (unless (if (eq expected :null) (null result) (equal result expected))
        (error "ModernBERT %s mismatch in %s: %S != %S"
               action (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT vocabulary/filter parity: %d cases\n" count)))
;;; convert-modernbert-basic-test.el ends here
