;;; convert-pooling-test.el --- pooling metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_POOLING_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((pooling-configs (make-hash-table :test 'equal))
           (modules (gethash "modules" case))
           (pooling-config (gethash "pooling_config" case))
           (embedding-config (gethash "embedding_config" case))
           (hparams (gethash "hparams" case)))
      (when (and modules pooling-config)
        (dolist (module modules)
          (let ((type (gethash "type" module)) (path (gethash "path" module)))
            (when (and (stringp type) (string-suffix-p "Pooling" type))
              (puthash path pooling-config pooling-configs)))))
      (let* ((actual (condition-case error-data
                         (mapcar (lambda (operation)
                                   (cons (symbol-name (car operation))
                                         (mapcar (lambda (value)
                                                   (if (symbolp value)
                                                       (symbol-name value)
                                                     value))
                                                 (cdr operation))))
                                 (nl-llm-convert-pooling-operations
                                  modules pooling-configs embedding-config hparams))
                       (error (error-message-string error-data))))
             (raw-error (gethash "expected_error" case))
             (expected-error (unless (eq raw-error :null) raw-error))
             (expected (gethash "expected_operations" case)))
        (unless (equal (if expected-error actual (if (stringp actual) :error actual))
                       (if expected-error expected-error expected))
          (error "Pooling parity mismatch in %s: %S != %S"
                 (gethash "name" case) actual
                 (if expected-error expected-error expected)))
        (setq count (1+ count)))))
  (princ (format "Pooling metadata parity: %d cases\n" count)))
;;; convert-pooling-test.el ends here
