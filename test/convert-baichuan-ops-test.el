;;; convert-baichuan-ops-test.el --- Baichuan metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAICHUAN_OPS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-baichuan-operations (gethash "hparams" case)))
           (actual (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation))) operations)))
      (unless (equal actual (gethash "expected" case))
        (error "Baichuan metadata mismatch in %s: %S != %S"
               (gethash "name" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "Baichuan metadata parity: %d cases\n" count)))
;;; convert-baichuan-ops-test.el ends here
