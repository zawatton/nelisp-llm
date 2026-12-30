;;; convert-fp8-layout-test.el --- FP8 layout config parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-fp8-layout-deep-equal (left right)
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t))
                (maphash (lambda (key value)
                           (unless (and (not (eq (gethash key right :missing) :missing))
                                        (convert-fp8-layout-deep-equal value (gethash key right)))
                             (setq same nil))) left)
                same)))
        ((and (consp left) (consp right))
         (and (convert-fp8-layout-deep-equal (car left) (car right))
              (convert-fp8-layout-deep-equal (cdr left) (cdr right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_FP8_LAYOUT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((preserve (eq (gethash "preserve" case) t))
           (actual (nl-llm-convert-fp8-layout-state (gethash "hparams" case) preserve))
           (expected (gethash "expected" case)))
      (unless (convert-fp8-layout-deep-equal actual expected)
        (error "FP8 layout config mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 quantization-layout parity: %d cases\n" count)))

;;; convert-fp8-layout-test.el ends here
