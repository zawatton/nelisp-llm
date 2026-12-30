;;; convert-eurobert-test.el --- EuroBERT method parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_EUROBERT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((action (gethash "action" case))
           (expected (gethash (if (equal action "filter") "expected" "expected_operations") case))
           (result
            (cond ((equal action "vocab")
                   (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           (nl-llm-convert-eurobert-vocab-operations)))
                  ((equal action "metadata")
                   (let ((pooling
                          (mapcar (lambda (operation)
                                    (cons (intern (car operation)) (cdr operation)))
                                  (gethash "pooling" case))))
                     (mapcar (lambda (operation)
                               (cons (symbol-name (car operation)) (cdr operation)))
                             (nl-llm-convert-eurobert-gguf-operations pooling))))
                  (t (let ((name (nl-llm-convert-eurobert-filter-tensor-name
                                  (gethash "tensor_name" case))))
                       (when name (list name (gethash "generator" case))))))))
      (unless (if (eq expected :null) (null result) (equal result expected))
        (error "EuroBERT %s mismatch in %s: %S != %S"
               action (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "EuroBERT method parity: %d cases\n" count)))
;;; convert-eurobert-test.el ends here
