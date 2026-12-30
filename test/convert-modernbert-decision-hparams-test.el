;;; convert-modernbert-decision-hparams-test.el --- decision hparams parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_HPARAMS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((encoder (gethash "encoder" case))
           (decision (gethash "decision" case))
           (result (nl-llm-convert-modernbert-decision-hparams encoder decision))
           (expected (gethash "expected" case)))
      (unless (equal (gethash "architectures" result) (gethash "architectures" expected))
        (error "ModernBERT decision hparams mismatch in %s: architectures" (gethash "name" case)))
      (unless (and (= (gethash "num_hidden_layers" result)
                      (gethash "num_hidden_layers" expected))
                   (equal (gethash "intermediate_size" result)
                          (gethash "intermediate_size" expected))
                   (equal (gethash "decision" result) decision))
        (error "ModernBERT decision hparams mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision hparams parity: %d cases\n" count)))
;;; convert-modernbert-decision-hparams-test.el ends here
