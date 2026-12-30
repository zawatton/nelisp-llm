;;; convert-fp8-map-names-test.el --- FP8 mapped weight names parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_FP8_MAP_NAMES_CASES"))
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
           (actual (nl-llm-convert-map-fp8-weight-names tensor-map
                                                       (gethash "tensor_name" case)))
           (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "FP8 mapped-name mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase FP8 mapped-name parity: %d cases\n" count)))

;;; convert-fp8-map-names-test.el ends here
