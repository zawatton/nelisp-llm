;;; convert-modernbert-decision-gguf-test.el --- decision metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (make-hash-table :test 'equal))
           (decision (gethash "decision" case))
           (entries (mapcar (lambda (entry) (cons (car entry) (cadr entry)))
                            (gethash "option_entries" case)))
           (_ (puthash "temperature_by_options" entries decision))
           (_ (puthash "decision" decision hparams))
           (operations (nl-llm-convert-modernbert-decision-gguf-operations hparams))
           (result (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           operations))
           (expected (gethash "expected_operations" case)))
      (unless (equal result expected)
        (error "ModernBERT decision metadata mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision metadata parity: %d cases\n" count)))
;;; convert-modernbert-decision-gguf-test.el ends here
