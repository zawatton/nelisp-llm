;;; convert-nomicbert-gguf-test.el --- NomicBERT metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_NOMICBERT_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-nomicbert-gguf-operations
                        (gethash "hparams" case) (gethash "is_moe" case)))
           (result (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           operations))
           (expected (gethash "expected_operations" case)))
      (unless (equal result expected)
        (error "NomicBERT metadata mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "NomicBERT metadata parity: %d cases\n" count)))
;;; convert-nomicbert-gguf-test.el ends here
