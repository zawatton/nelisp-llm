;;; convert-afmoe-test.el --- Afmoe metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_AFMOE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (actual (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           (nl-llm-convert-afmoe-gguf-operations hparams)))
           (expected (gethash "operations" case)))
      (unless (equal actual expected)
        (error "Afmoe metadata mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Afmoe metadata parity: %d cases\n" count)))
;;; convert-afmoe-test.el ends here
