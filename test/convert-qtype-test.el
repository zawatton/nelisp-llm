;;; convert-qtype-test.el --- output type parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_QTYPE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (records (gethash "records" case))
           (expected (and records (cadr (car records))))
           (type (nl-llm-convert-tensor-output-type
                  (gethash "file_type" case) (gethash "tensor_name" case)
                  (gethash "shape" case)
                  (let ((force (gethash "forced_type" case)))
                    (if (eq force :false) nil force))
                  (eq (gethash "requires_f32" case) t)
                  (eq (gethash "embedding" case) t)))
           (actual (nl-llm-convert-quantized-type-fallback
                    type (gethash "shape" case))))
      (unless (and (= (length records) 1) (equal expected actual))
        (error "prepare_tensors output type case %s differs: expected %S got %S"
               name expected actual))
      (setq count (1+ count))))
  (princ (format "prepare_tensors output type parity: %d cases\n" count)))

;;; convert-qtype-test.el ends here
