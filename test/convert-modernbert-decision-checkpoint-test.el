;;; convert-modernbert-decision-checkpoint-test.el --- checkpoint detection parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_CHECKPOINT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((result (and (nl-llm-convert-modernbert-decision-checkpoint-p
                        (gethash "directory" case)) t))
          (expected (eq (gethash "expected" case) t)))
      (unless (eq (not (null result)) expected)
        (error "ModernBERT checkpoint detection mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision checkpoint parity: %d cases\n" count)))
;;; convert-modernbert-decision-checkpoint-test.el ends here
