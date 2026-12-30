;;; convert-roberta-vocab-test.el --- RoBERTa vocab dispatch parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_ROBERTA_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((present (if (eq (gethash "json_exists" case) :false) :false t))
           (hparams (gethash "hparams" case))
           (type-count (gethash "type_vocab_size" hparams :missing))
           (result (if (eq type-count :missing)
                       (nl-llm-convert-roberta-vocab-operations present)
                     (nl-llm-convert-roberta-vocab-operations present type-count)))
           (expected (gethash "expected_operations" case)))
      (unless (equal (mapcar (lambda (operation)
                               (cons (symbol-name (car operation)) (cdr operation))) result)
                     expected)
        (error "RoBERTa vocab dispatch mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "RoBERTa vocab dispatch parity: %d cases\n" count)))
;;; convert-roberta-vocab-test.el ends here
