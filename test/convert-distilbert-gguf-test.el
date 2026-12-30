;;; convert-distilbert-gguf-test.el --- DistilBERT metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_DISTILBERT_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-distilbert-gguf-operations))
           (result (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           operations))
           (expected (gethash "expected_operations" case)))
      (unless (equal result expected)
        (error "DistilBERT metadata mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "DistilBERT metadata parity: %d cases\n" count)))
;;; convert-distilbert-gguf-test.el ends here
