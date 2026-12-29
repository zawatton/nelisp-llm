;;; convert-special-vocab-config-test.el --- config token ID parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_SPECIAL_VOCAB_CONFIG_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (vocab (nl-llm-convert-special-vocab-create (gethash "limit" case)))
           (actual-result nil))
      (setf (nl-llm-convert-special-vocab-special-token-types vocab)
            (gethash "types" case))
      (setq actual-result
            (nl-llm-convert-special-vocab-load-config
             vocab (let ((config (gethash "config" case)))
                     (if (eq config :null) :missing config))))
      (let ((ids (gethash "ids" expected)) (actual (nl-llm-convert-special-vocab-special-token-ids vocab)))
        (unless (and (eq actual-result (gethash "result" expected))
                     (= (hash-table-count ids) (if actual (hash-table-count actual) 0))
                     (let ((same t))
                       (maphash (lambda (key value)
                                  (unless (equal (gethash key actual 'missing) value)
                                    (setq same nil))) ids)
                       same))
          (setq failed (1+ failed))
          (when (< failed 6)
            (princ (format "Config token mismatch %S expected=%S ids=%S result=%S\n"
                           (gethash "source" case) expected actual actual-result)))))))
  (when (> failed 0) (error "%d config token cases failed" failed))
  (princ (format "SpecialVocab config token parity: %d cases\n" (length cases))))
;;; convert-special-vocab-config-test.el ends here
