;;; convert-prepare-fp8-test.el --- prepare_tensors FP8 guard parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_PREPARE_FP8_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((pairs (append
                   (mapcar (lambda (pair) (cons (car pair) (cadr pair)))
                           (gethash "weights" case))
                   (mapcar (lambda (name) (cons name "float32"))
                           (gethash "tensors" case))))
           (actual (condition-case err
                       (nl-llm-convert-check-fp8-weight-scales pairs)
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (equal expected-error (cadr actual)))
            (error "prepare_tensors FP8 error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (unless (eq actual t)
          (error "prepare_tensors FP8 guard mismatch in %s: %S"
                 (gethash "name" case) actual)))
      (setq count (1+ count))))
  (princ (format "prepare_tensors FP8 guard parity: %d cases\n" count)))

;;; convert-prepare-fp8-test.el ends here
