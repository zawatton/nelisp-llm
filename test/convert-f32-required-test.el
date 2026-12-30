;;; convert-f32-required-test.el --- F32 required tensor rule parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_F32_REQUIRED_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((bid (gethash "bid" case))
           (actual (nl-llm-convert-tensor-requires-f32-p
                    (gethash "architecture" case) (gethash "new_name" case)
                    (unless (eq bid :null) bid) (gethash "n_dims" case)))
           (expected (gethash "expected" case)))
      (unless (eq (and actual t) (if (eq expected :false) nil t))
        (error "F32-required mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase F32-required parity: %d cases\n" count)))

;;; convert-f32-required-test.el ends here
