;;; convert-scale-trivial-test.el --- scale triviality parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_SCALE_TRIVIAL_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-scale-is-trivial-p
                   (gethash "numel" case) (gethash "sum" case)))
          (expected (gethash "expected" case)))
      (unless (eq (and actual t) (if (eq expected :false) nil t))
        (error "scale triviality mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase scale triviality parity: %d cases\n" count)))

;;; convert-scale-trivial-test.el ends here
