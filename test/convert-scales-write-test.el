;;; convert-scales-write-test.el --- per-expert scale writer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_SCALES_WRITE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((values (gethash "values" case))
           (plan (nl-llm-convert-scales-tensor-write-plan
                  (gethash "tensor_name" case) values))
           (actual (if plan (list (list (car plan) (cadr plan))) nil))
           (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "per-expert scale writer mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase per-expert scale writer parity: %d cases\n" count)))

;;; convert-scales-write-test.el ends here
