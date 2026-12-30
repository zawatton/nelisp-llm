;;; convert-beam-init-test.el --- Beam initializer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-beam-init-test--equal (left right)
  "Compare nested JSON hash tables LEFT and RIGHT recursively."
  (if (and (hash-table-p left) (hash-table-p right))
      (let ((same (= (hash-table-count left) (hash-table-count right))))
        (maphash (lambda (key value)
                   (unless (and (gethash key right :missing)
                                (convert-beam-init-test--equal
                                 value (gethash key right)))
                     (setq same nil)))
                 left)
        same)
    (equal left right)))

(let* ((file (getenv "CONVERT_BEAM_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((result (condition-case error-data
                       (nl-llm-convert-beam-initial-state
                        (gethash "hparams" case)
                        (gethash "base_rope_parameters" case))
                     (error (error-message-string error-data))))
           (raw-error (gethash "expected_error" case))
           (expected-error (unless (eq raw-error :null) raw-error)))
      (if expected-error
          (unless (equal result expected-error)
            (error "Beam initializer error mismatch in %s: %S != %S"
                   (gethash "name" case) result expected-error))
        (unless (and (listp result)
                     (= (plist-get result :dense-leading-count)
                        (gethash "expected_dense_leading_count" case))
                     (convert-beam-init-test--equal
                      (plist-get result :rope-parameters)
                      (gethash "expected_rope_parameters" case))
                     (eq (gethash "expected_expert_state" case) :false))
          (error "Beam initializer output mismatch in %s: %S"
                 (gethash "name" case) result)))
      (setq count (1+ count))))
  (princ (format "Beam initializer parity: %d cases\n" count)))
;;; convert-beam-init-test.el ends here
