;;; convert-bienenelfe1-init-test.el --- Bienenelfe1 hparam parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bienenelfe1-init-value-equal (left right)
  (cond
   ((and (hash-table-p left) (hash-table-p right))
    (and (= (hash-table-count left) (hash-table-count right))
         (let ((same t) (missing (make-symbol "missing")))
           (maphash (lambda (key value)
                      (unless (and (not (eq (gethash key right missing) missing))
                                   (convert-bienenelfe1-init-value-equal value (gethash key right)))
                        (setq same nil))) left)
           same)))
   ((and (consp left) (consp right))
    (and (convert-bienenelfe1-init-value-equal (car left) (car right))
         (convert-bienenelfe1-init-value-equal (cdr left) (cdr right))))
   (t (equal left right))))

(let* ((file (getenv "CONVERT_BIENENELFE1_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (copy-hash-table (gethash "hparams" case)))
           (result (nl-llm-convert-bienenelfe1-init-hparams hparams))
           (expected (gethash "expected" case)))
      (unless (convert-bienenelfe1-init-value-equal result expected)
        (error "Bienenelfe1 init mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "Bienenelfe1 init parity: %d cases\n" count)))
;;; convert-bienenelfe1-init-test.el ends here
