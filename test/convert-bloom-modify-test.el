;;; convert-bloom-modify-test.el --- Bloom QKV tensor parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BLOOM_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((head-value (gethash "n_head" case))
           (embed-value (gethash "n_embed" case))
           (heads (unless (eq head-value :null) head-value))
           (embed (unless (eq embed-value :null) embed-value))
           (actual nil)
           (actual-error nil))
      (condition-case error-data
          (setq actual (nl-llm-convert-bloom-modify-tensor-step
                        (gethash "source_name" case) (gethash "values" case) heads embed))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "Bloom modify error mismatch in %s: %S != %S"
                     (gethash "name" case) actual-error expected-error))
          (unless (and (equal (car actual) (gethash "expected_name" case))
                       (equal (cdr actual) (gethash "expected_data" case)))
            (error "Bloom QKV mismatch in %s: %S != (%S . %S)"
                   (gethash "name" case) actual
                   (gethash "expected_name" case) (gethash "expected_data" case)))))
      (setq count (1+ count))))
  (princ (format "Bloom QKV tensor parity: %d cases\n" count)))
;;; convert-bloom-modify-test.el ends here
