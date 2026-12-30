;;; convert-bailingmoe3-simple-modify-test.el --- BailingMoeV3 tensor rewrite parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bailingmoe3-simple-modify--nested-list (value)
  (if (vectorp value)
      (mapcar #'convert-bailingmoe3-simple-modify--nested-list
              (append value nil))
    value))

(let* ((file (getenv "CONVERT_BAILINGMOE3_SIMPLE_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((shape (gethash "shape" case))
           (data (convert-bailingmoe3-simple-modify--nested-list
                  (gethash "input_data" case)))
           (full (gethash "full" case :false))
           (actual (condition-case err
                       (nl-llm-convert-bailingmoe3-simple-modify
                        (gethash "tensor" case) data (gethash "bid" case) full)
                     (error (list :error (error-message-string err))))))
      (if (gethash "expected_error" case)
          (unless (and (consp actual) (eq (car actual) :error)
                       (string-prefix-p (gethash "expected_error" case)
                                        (cadr actual)))
            (error "BailingMoeV3 error mismatch in %s: %S"
                   (gethash "name" case) actual))
        (unless (and (consp actual)
                     (equal (car actual) (gethash "expected_name" case))
                     (equal (convert-bailingmoe3-simple-modify--nested-list (cdr actual))
                            (convert-bailingmoe3-simple-modify--nested-list
                             (gethash "expected_data" case))))
          (error "BailingMoeV3 tensor mismatch in %s: %S" (gethash "name" case) actual)))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 ordinary tensor rewrite parity: %d cases\n" count)))

;;; convert-bailingmoe3-simple-modify-test.el ends here
