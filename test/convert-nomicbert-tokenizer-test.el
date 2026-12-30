;;; convert-nomicbert-tokenizer-test.el --- NomicBERT tokenizer kind parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_NOMICBERT_TOKENIZER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((model (gethash "tokenizer_json" case))
           (result (condition-case error-data
                       (nl-llm-convert-nomicbert-tokenizer-xlmr-p model)
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error))
           (expected (gethash "expected" case)))
      (unless (if expected-error
                  (and (stringp result) (equal result expected-error))
                (equal (if (eq result :false) :false result) expected))
        (error "NomicBERT tokenizer-kind mismatch in %s: %S != %S"
               (gethash "name" case) result
               (if expected-error expected-error expected)))
      (setq count (1+ count))))
  (princ (format "NomicBERT tokenizer-kind parity: %d cases\n" count)))
;;; convert-nomicbert-tokenizer-test.el ends here
