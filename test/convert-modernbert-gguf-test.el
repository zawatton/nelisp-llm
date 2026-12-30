;;; convert-modernbert-gguf-test.el --- ModernBERT metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-modernbert-gguf-operations
                        (gethash "hparams" case)))
           (result (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           operations))
           (expected (gethash "expected_operations" case)))
      (unless (equal result expected)
        (error "ModernBERT metadata mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT metadata parity: %d cases\n" count)))
;;; convert-modernbert-gguf-test.el ends here
