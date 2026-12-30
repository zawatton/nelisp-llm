;;; convert-modernbert-decision-template-test.el --- template parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_TEMPLATE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((architecture (gethash "architecture" case))
           (result (nl-llm-convert-modernbert-decision-template
                    (gethash "cls" case) (gethash "sep" case) (gethash "mask" case)
                    (equal architecture "JuliaDecisionModel")))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "ModernBERT decision template mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision template parity: %d cases\n" count)))
;;; convert-modernbert-decision-template-test.el ends here
