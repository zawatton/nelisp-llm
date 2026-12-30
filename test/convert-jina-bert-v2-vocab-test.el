;;; convert-jina-bert-v2-vocab-test.el --- JinaBertV2 vocab parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_JINA_BERT_V2_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((config (gethash "config" case))
           (class (gethash "tokenizer_class" config :missing))
           (tokenizer (gethash "tokenizer" case :missing))
           (json-present (not (eq tokenizer :missing)))
           (pre-config (and json-present (gethash "pre_tokenizer" tokenizer)))
           (pre-type (if pre-config (gethash "type" pre-config) :null))
           (result (condition-case error-data
                       (nl-llm-convert-jina-bert-v2-vocab-dispatch
                        class (if json-present t :false) pre-type)
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error))
           (expected-operations (gethash "expected_operations" case)))
      (unless (if expected-error
                  (and (stringp result) (equal result expected-error))
                (equal (mapcar (lambda (operation)
                                 (cons (replace-regexp-in-string
                                        "-" "_" (symbol-name (car operation)))
                                       (cdr operation))) result)
                       expected-operations))
        (error "JinaBERT v2 vocab mismatch in %s: %S != %S"
               (gethash "name" case) result
               (if expected-error expected-error expected-operations)))
      (setq count (1+ count))))
  (princ (format "JinaBERT v2 vocab parity: %d cases\n" count)))
;;; convert-jina-bert-v2-vocab-test.el ends here
