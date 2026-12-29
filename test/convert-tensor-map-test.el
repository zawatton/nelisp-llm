;;; convert-tensor-map-test.el --- tensor mapping parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_TENSOR_MAP_CASES"))
       (models (with-temp-buffer
                 (insert-file-contents file)
                 (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (lookups 0))
  (dolist (model models)
    (let* ((mapping (nl-llm-convert-build-tensor-map
                     (gethash "architecture" model) (gethash "blocks" model)))
           (queries (gethash "queries" model)))
      (dolist (query queries)
        (let* ((key (gethash "key" query))
               (suffixes (gethash "suffixes" query))
               (expected (gethash "result" query))
               (actual (nl-llm-convert-tensor-type-and-name mapping key suffixes))
               (actual-value (and actual (list (car actual) (cdr actual)))))
          (unless (if (eq expected :null)
                      (null actual)
                    (equal expected actual-value))
            (error "tensor map %s %s differs: expected %S got %S"
                   (gethash "architecture" model) key expected actual-value))
          (unless (and (equal (if (eq expected :null) nil (cadr expected))
                              (nl-llm-convert-tensor-name mapping key suffixes))
                       (equal (if (eq expected :null) nil (car expected))
                              (nl-llm-convert-tensor-type mapping key suffixes)))
            (error "tensor map type/name accessors differ for %s" key))
          (setq lookups (1+ lookups))))))
  (princ (format "tensor mapping parity: %d lookups across %d maps\n"
                 lookups (length models))))

;;; convert-tensor-map-test.el ends here
