;;; convert-beam-vocab-test.el --- Beam vocabulary return-token parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((return-id (gethash "return_id" case))
           (tokenizer-present (not (gethash "tokenizer_is_none" case)))
           (result (condition-case error-data
                       (nl-llm-convert-beam-return-token-operation
                        return-id tokenizer-present)
                     (error (error-message-string error-data))))
           (expected-error (gethash "expected_error" case))
           (calls (gethash "expected_calls" case))
           (expected-op (cadr calls))
           (expected (if expected-op
                         (list (intern (car expected-op)) (cadr expected-op))
                       nil)))
      (unless (and (equal result (if (eq expected-error :null) expected expected-error))
                   (equal (caar calls) "set_vocab_gpt2"))
        (error "Beam set_vocab mismatch in %s: %S != %S; error %S"
               (gethash "name" case) result expected expected-error))
      (setq count (1+ count))))
  (princ (format "Beam set_vocab parity: %d cases\n" count)))
;;; convert-beam-vocab-test.el ends here
