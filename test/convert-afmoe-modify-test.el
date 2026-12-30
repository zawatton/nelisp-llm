;;; convert-afmoe-modify-test.el --- Afmoe expert modify parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_AFMOE_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((state (make-hash-table :test 'eql))
          (actual nil)
          (expected (gethash "outputs" case)))
      (dolist (item (gethash "inputs" case))
        (setq actual
              (append actual
                      (nl-llm-convert-afmoe-modify-step
                       state (gethash "data" item) (gethash "name" item)
                       (gethash "bid" item) (gethash "blocks" case)
                       (gethash "experts" case)
                       (lambda (name data _bid) (list (list name data)))))))
      (unless (equal actual expected)
        (error "Afmoe expert modify mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Afmoe expert modify parity: %d cases\n" count)))
;;; convert-afmoe-modify-test.el ends here
