;;; convert-nvfp4-detection-test.el --- NVFP4 config detection parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_NVFP4_DETECTION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-is-nvfp4-compressed-tensors-p
                   (gethash "method" case) (gethash "format" case)
                   (gethash "groups" case)))
          (expected (gethash "expected" case)))
      (unless (eq (and actual t) (if (eq expected :false) nil t))
        (error "NVFP4 detection mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "NVFP4 compressed-tensors detection parity: %d cases\n" count)))

;;; convert-nvfp4-detection-test.el ends here
