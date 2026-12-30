;;; convert-xlmr-vocab-test.el --- XLM-RoBERTa vocab dispatch -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_XLMR_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((result (mapcar #'symbol-name (nl-llm-convert-xlmr-vocab-dispatch))))
      (unless (equal result (gethash "expected_operations" case))
        (error "XLM-RoBERTa vocab dispatch mismatch: %S" result))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa vocab dispatch parity: %d cases\n" count)))
;;; convert-xlmr-vocab-test.el ends here
