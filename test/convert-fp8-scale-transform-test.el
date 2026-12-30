;;; convert-fp8-scale-transform-test.el --- FP8 scale transform parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_FP8_SCALE_TRANSFORM_CASES"))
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
           (overridden (eq (gethash "overridden" case) t))
           (actual (nl-llm-convert-transform-fp8-scale
                    tensor-map (gethash "tensor_name" case) "scale-sentinel" overridden))
           (expected (or (gethash "expected" case) :null)))
      (unless (equal actual expected)
        (error "FP8 scale-transform mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase FP8 scale-transform parity: %d cases\n" count)))

;;; convert-fp8-scale-transform-test.el ends here
