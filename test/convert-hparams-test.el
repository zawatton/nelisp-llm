;;; convert-hparams-test.el --- config loading parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(defun convert-hparams-test-equal (left right)
  "Compare parsed JSON values LEFT and RIGHT recursively."
  (cond ((and (hash-table-p left) (hash-table-p right))
         (and (= (hash-table-count left) (hash-table-count right))
              (let ((same t))
                (maphash (lambda (key value)
                           (let* ((missing (make-symbol "missing"))
                                  (actual (gethash key right missing)))
                             (if (eq actual missing)
                                 (setq same nil)
                               (setq same (and same
                                               (convert-hparams-test-equal
                                                value actual))))))
                         left)
                same)))
        ((and (consp left) (consp right))
         (and (= (length left) (length right))
              (cl-every #'convert-hparams-test-equal left right)))
        ((and (numberp left) (numberp right)) (= left right))
        (t (equal left right))))

(let* ((root (getenv "CONVERT_HPARAMS_CASE_DIR"))
       (cases-file (expand-file-name "hparams-cases.json" root))
       (cases (with-temp-buffer
                (insert-file-contents cases-file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (directory (expand-file-name (gethash "directory" case) root))
           (actual-error nil)
           (actual (condition-case err
                       (nl-llm-convert-load-hparams
                        directory (eq (gethash "mistral" case) t)
                        (eq (gethash "guess" case) t))
                     (error (setq actual-error (error-message-string err)) nil))))
      (if (gethash "error" case)
          (unless (equal (gethash "error" case) actual-error)
            (error "load_hparams case %s error differs: expected %S got %S"
                   name (gethash "error" case) actual-error))
        (unless (and (null actual-error)
                     (convert-hparams-test-equal (gethash "result" case) actual))
          (error "load_hparams case %s differs: expected %S got %S"
                 name (gethash "result" case) actual)))
      (setq count (1+ count))))
  (princ (format "load_hparams parity: %d cases\n" count)))

;;; convert-hparams-test.el ends here
