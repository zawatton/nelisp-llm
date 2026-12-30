;;; convert-bert-vocab-test.el --- BERT vocabulary parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BERT_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((tokens (gethash "tokens" case))
           (types (gethash "token_types" case))
           (pre (gethash "pre_tokenizer" case))
           (count-present (gethash "type_vocab_size" case :missing))
           (result (condition-case error-data
                       (if (eq count-present :missing)
                           (nl-llm-convert-bert-vocab-operations tokens types pre)
                         (nl-llm-convert-bert-vocab-operations
                          tokens types pre count-present))
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error))
           (expected (gethash "expected_operations" case)))
      (unless (if expected-error
                  (equal result expected-error)
                (and (= (length tokens) (gethash "expected_vocab_size" case))
                     (equal (mapcar (lambda (operation)
                                      (cons (symbol-name (car operation)) (cdr operation)))
                                    result)
                            expected)))
        (error "BERT vocabulary mismatch in %s: %S != %S"
               (gethash "name" case) result
               (if expected-error expected-error expected)))
      (setq count (1+ count))))
  (princ (format "BERT vocabulary parity: %d cases\n" count)))
;;; convert-bert-vocab-test.el ends here
