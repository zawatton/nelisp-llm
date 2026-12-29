;;; convert-hparam-test.el --- ModelBase.find_hparam parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(defun convert-hparam-test-equal (left right)
  "Compare JSON values LEFT and RIGHT recursively."
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t))
                (maphash (lambda (key value)
                           (let* ((missing (make-symbol "missing"))
                                  (actual (gethash key right missing)))
                             (if (eq actual missing)
                                 (setq same nil)
                               (setq same (and same
                                               (convert-hparam-test-equal
                                                value actual))))))
                         left)
                same)))
        ((and (consp left) (consp right))
         (and (= (length left) (length right))
              (cl-every #'convert-hparam-test-equal left right)))
        ((and (numberp left) (numberp right)) (= left right))
        (t (equal left right))))

(let* ((root (getenv "CONVERT_HPARAM_CASE_DIR"))
       (cases-file (expand-file-name "hparam-cases.json" root))
       (cases (with-temp-buffer
                (insert-file-contents cases-file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (expected-error (gethash "error" case))
           (actual-error nil)
           (actual (condition-case err
                       (nl-llm-convert-find-hparam
                        (gethash "hparams" case) (gethash "keys" case)
                        (eq (gethash "optional" case) t))
                     (error (setq actual-error (error-message-string err)) nil))))
      (if expected-error
          (unless (equal expected-error actual-error)
            (error "find_hparam case %s error differs: expected %S got %S"
                   name expected-error actual-error))
        (let ((expected (gethash "result" case)))
          (unless (if (eq expected :null)
                      (or (null actual) (eq actual :null))
                    (convert-hparam-test-equal expected actual))
            (error "find_hparam case %s differs: expected %S got %S"
                   name expected actual))))
      (setq count (1+ count))))
  (princ (format "find_hparam parity: %d cases\n" count)))

;;; convert-hparam-test.el ends here
