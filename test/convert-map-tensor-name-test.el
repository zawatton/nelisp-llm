;;; convert-map-tensor-name-test.el --- tensor name mapping parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MAP_TENSOR_NAME_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (maps (make-hash-table :test 'equal))
       (count 0))
  (dolist (case cases)
    (let* ((architecture (gethash "architecture" case))
           (tensor-map (or (gethash architecture maps)
                           (let ((map (nl-llm-convert-build-tensor-map
                                       architecture (gethash "blocks" case))))
                             (puthash architecture map maps)
                             map)))
           (actual (condition-case err
                       (nl-llm-convert-map-tensor-name tensor-map (gethash "tensor_name" case))
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (equal expected-error (cadr actual)))
            (error "tensor-name mapping error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (unless (equal actual (gethash "expected" case))
          (error "tensor-name mapping mismatch in %s: %S / %S"
                 (gethash "name" case) actual (gethash "expected" case))))
      (setq count (1+ count))))
  (princ (format "ModelBase tensor-name map parity: %d cases\n" count)))

;;; convert-map-tensor-name-test.el ends here
