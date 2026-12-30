;;; convert-nomicbert-vocab-test.el --- NomicBERT vocab dispatch parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_NOMICBERT_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((xlmr (if (eq (gethash "xlmroberta" case) :false) :false t))
           (result (mapcar (lambda (operation) (symbol-name operation))
                           (nl-llm-convert-nomicbert-vocab-dispatch xlmr)))
           (expected (gethash "expected_operations" case)))
      (unless (equal result expected)
        (error "NomicBERT vocab dispatch mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "NomicBERT vocab dispatch parity: %d cases\n" count)))
;;; convert-nomicbert-vocab-test.el ends here
