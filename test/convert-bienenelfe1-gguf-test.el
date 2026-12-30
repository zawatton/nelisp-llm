;;; convert-bienenelfe1-gguf-test.el --- Bienenelfe1 GGUF parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BIENENELFE1_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-bienenelfe1-gguf-operations
                        (gethash "hparams" case)))
           (result (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           operations))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "Bienenelfe1 GGUF mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "Bienenelfe1 GGUF metadata parity: %d cases\n" count)))
;;; convert-bienenelfe1-gguf-test.el ends here
