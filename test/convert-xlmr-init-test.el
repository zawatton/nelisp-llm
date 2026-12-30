;;; convert-xlmr-init-test.el --- XLM-RoBERTa init parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-xlmr-init-value-equal (left right)
  (cond
   ((and (hash-table-p left) (hash-table-p right))
    (and (= (hash-table-count left) (hash-table-count right))
         (let ((same t) (missing (make-symbol "missing")))
           (maphash (lambda (key value)
                      (unless (and (not (eq (gethash key right missing) missing))
                                   (convert-xlmr-init-value-equal value (gethash key right)))
                        (setq same nil))) left)
           same)))
   ((and (consp left) (consp right))
    (and (convert-xlmr-init-value-equal (car left) (car right))
         (convert-xlmr-init-value-equal (cdr left) (cdr right))))
   (t (equal left right))))

(let* ((file (getenv "CONVERT_XLMR_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((provided (gethash "provided" case))
           (loaded (gethash "loaded" case))
           (state (nl-llm-convert-xlmr-init-state
                   (if (eq provided :null) :null provided) loaded))
           (expected (gethash "expected" case)))
      (unless (and (convert-xlmr-init-value-equal (car state) (gethash "hparams" expected))
                   (equal (cadr state) (gethash "arch" expected))
                   (equal (if (car (cddr state)) (car (cddr state)) nil)
                          (let ((names (gethash "lora_names" expected)))
                            (if names names nil)))
                   (eq (nth 3 state) (if (eq (gethash "load_called" expected) t) t nil))
                   (equal (nth 4 state) (gethash "trace" expected)))
        (error "XLM-RoBERTa init mismatch in %s: %S != %S"
               (gethash "name" case) state expected))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa init parity: %d cases\n" count)))
;;; convert-xlmr-init-test.el ends here
