;;; convert-modernbert-decision-vocab-test.el --- decision vocab parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-modernbert-decision-vocab-equal (left right)
  (cond
   ((and (hash-table-p left) (hash-table-p right))
    (and (= (hash-table-count left) (hash-table-count right))
         (let ((same t) (missing (make-symbol "missing")))
           (maphash (lambda (key value)
                      (unless (and (not (eq (gethash key right missing) missing))
                                   (convert-modernbert-decision-vocab-equal
                                    value (gethash key right)))
                        (setq same nil))) left)
           same)))
   ((and (consp left) (consp right))
    (and (convert-modernbert-decision-vocab-equal (car left) (car right))
         (convert-modernbert-decision-vocab-equal (cdr left) (cdr right))))
   (t (equal left right))))

(let* ((file (getenv "CONVERT_MODERNBERT_DECISION_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((operations (nl-llm-convert-modernbert-decision-vocab-operations
                        (gethash "config" case) (gethash "architecture" case)))
           (result (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation)))
                           operations))
           (expected (gethash "expected_operations" case)))
      (unless (convert-modernbert-decision-vocab-equal result expected)
        (error "ModernBERT decision vocab mismatch in %s" (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "ModernBERT decision vocabulary parity: %d cases\n" count)))
;;; convert-modernbert-decision-vocab-test.el ends here
