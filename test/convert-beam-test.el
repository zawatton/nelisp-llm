;;; convert-beam-test.el --- Beam parameter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (mapcar (lambda (operation)
                      (cons (symbol-name (car operation)) (cdr operation)))
                    (nl-llm-convert-beam-gguf-operations
                     (gethash "hparams" case)
                     (gethash "dense_leading_count" case))))
           (expected (gethash "operations" case)))
      (unless (equal actual expected)
        (error "Beam metadata mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Beam metadata parity: %d cases\n" count)))
;;; convert-beam-test.el ends here
