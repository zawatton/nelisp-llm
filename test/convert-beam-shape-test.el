;;; convert-beam-shape-test.el --- Beam tensor shape parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_SHAPE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case error-data
                       (progn
                         (nl-llm-convert-beam-validate-tensor-shape
                          (gethash "tensor_name" case)
                          (gethash "shape" case)
                          (gethash "block_id" case)
                          (gethash "dense_leading_count" case)
                          (gethash "hparams" case))
                         nil)
                     (error (error-message-string error-data))))
           (expected (gethash "error" (gethash "expected" case))))
      (unless (equal actual expected)
        (error "Beam shape mismatch in %s for %s %S: %S != %S"
               (gethash "name" case) (gethash "tensor_name" case)
               (gethash "shape" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Beam tensor shape parity: %d cases\n" count)))
;;; convert-beam-shape-test.el ends here
