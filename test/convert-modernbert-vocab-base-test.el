;;; convert-modernbert-vocab-base-test.el --- ModernBERT base vocab parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_VOCAB_BASE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((result (nl-llm-convert-modernbert-vocab-base
                    (gethash "tokens" case) (gethash "token_types" case)
                    (gethash "pre_tokenizer" case)))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "ModernBERT base-vocab mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT base-vocabulary parity: %d cases\n" count)))
;;; convert-modernbert-vocab-base-test.el ends here
