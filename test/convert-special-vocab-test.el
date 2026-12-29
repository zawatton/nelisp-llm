;;; convert-special-vocab-test.el --- SpecialVocab token ID parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(defun convert-special-vocab-test-map-equal (expected actual)
  "Compare EXPECTED token map with ACTUAL token table."
  (and (= (hash-table-count expected) (if actual (hash-table-count actual) 0))
       (let ((same t))
         (maphash (lambda (key value)
                    (unless (and actual (equal (gethash key actual 'missing) value))
                      (setq same nil)))
                  expected)
         same)))

(let* ((file (getenv "CONVERT_SPECIAL_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-ok (eq (gethash "ok" expected) t))
           (vocab (nl-llm-convert-special-vocab-create (gethash "n_vocab" case)))
           (actual-error nil))
      (condition-case error-data
          (dolist (call (gethash "calls" case))
            (nl-llm-convert-special-vocab-set-token vocab (car call) (cadr call)))
        (error (setq actual-error (error-message-string error-data))))
      (let ((matches
             (and (convert-special-vocab-test-map-equal
                   (gethash "ids" expected)
                   (nl-llm-convert-special-vocab-special-token-ids vocab))
                  (if expected-ok
                      (null actual-error)
                    (equal actual-error (gethash "error" expected))))))
        (unless matches
          (setq failed (1+ failed))
          (when (< failed 6)
            (princ (format "SpecialVocab mismatch %S expected=%S ids=%S error=%S\n"
                           (gethash "source" case) expected
                           (nl-llm-convert-special-vocab-special-token-ids vocab)
                           actual-error)))))))
  (when (> failed 0) (error "%d SpecialVocab cases failed" failed))
  (princ (format "SpecialVocab token ID parity: %d cases\n" (length cases))))
;;; convert-special-vocab-test.el ends here
