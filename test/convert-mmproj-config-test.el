;;; convert-mmproj-config-test.el --- Mmproj config selection parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-mmproj-config--equal (left right)
  "Compare JSON-shaped LEFT and RIGHT recursively."
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t) (missing (make-symbol "missing")))
                (maphash (lambda (key value)
                           (unless (and (not (eq (gethash key right missing) missing))
                                        (convert-mmproj-config--equal value (gethash key right)))
                             (setq same nil)))
                         left)
                same)))
        ((and (listp left) (listp right))
         (and (= (length left) (length right))
              (cl-every #'identity
                        (cl-mapcar #'convert-mmproj-config--equal left right))))
        (t (equal left right))))

(let* ((file (getenv "CONVERT_MMPROJ_CONFIG_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-mmproj-configs
                   (gethash "global" case) (gethash "hparams" case)
                   (gethash "mistral" case)))
          (expected (gethash "expected" case)))
      (unless (convert-mmproj-config--equal expected actual)
        (error "Mmproj config mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Mmproj config parity: %d cases\n" count)))

;;; convert-mmproj-config-test.el ends here
