;;; convert-prec-a4-test.el --- NVFP4 activation-tag parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-prec-a4-deep-equal (left right)
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t))
                (maphash (lambda (key value)
                           (unless (and (not (eq (gethash key right :missing) :missing))
                                        (convert-prec-a4-deep-equal value (gethash key right)))
                             (setq same nil))) left)
                same)))
        ((and (consp left) (consp right))
         (and (convert-prec-a4-deep-equal (car left) (car right))
              (convert-prec-a4-deep-equal (cdr left) (cdr right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_PREC_A4_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((layers (gethash "layers" case))
           (prec (gethash "prec" case))
           (actual (nl-llm-convert-tag-prec-a4
                    (gethash "hf_name" case) (gethash "gguf_name" case)
                    (gethash "global" case) layers prec)))
      (unless (convert-prec-a4-deep-equal actual (gethash "expected" case))
        (error "NVFP4 A4-tag mismatch in %s: %S / %S"
               (gethash "name" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "ModelBase NVFP4 A4-tag parity: %d cases\n" count)))

;;; convert-prec-a4-test.el ends here
