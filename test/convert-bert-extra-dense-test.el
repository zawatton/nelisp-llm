;;; convert-bert-extra-dense-test.el --- BERT dense tensor parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BERT_EXTRA_DENSE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((result (condition-case error-data
                      (nl-llm-convert-bert-extra-dense-tensor
                       (gethash "modules" case)
                       (equal (gethash "arch" case) "BERT")
                       (gethash "directory" case)
                       (gethash "config" case)
                       (gethash "weight" case))
                    (error (list :error (cadr error-data))))))
      (if (gethash "expected_error" case)
          (unless (and (equal (car-safe result) :error)
                       (equal (cadr result) (gethash "expected_error" case)))
            (error "BERT dense expected an error in %s: %S"
                   (gethash "name" case) result))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (car result))))
          (unless (and (not (eq (car-safe result) :error))
                     (equal operations (gethash "expected_operations" case))
                     (equal (cadr result) (gethash "expected_tensors" case)))
            (error "BERT dense mismatch in %s: %S" (gethash "name" case) result))))
      (setq count (1+ count))))
  (princ (format "BERT dense extra-tensor parity: %d cases\n" count)))
;;; convert-bert-extra-dense-test.el ends here
