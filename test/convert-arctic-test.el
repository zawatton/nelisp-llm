;;; convert-arctic-test.el --- Arctic parameter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_ARCTIC_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           (nl-llm-convert-arctic-gguf-operations
                            (gethash "hparams" case))))
           (expected (gethash "operations" case)))
      (unless (equal actual expected)
        (error "Arctic metadata mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Arctic metadata parity: %d cases\n" count)))
;;; convert-arctic-test.el ends here
