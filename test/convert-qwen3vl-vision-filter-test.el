;;; convert-qwen3vl-vision-filter-test.el --- Qwen3VL vision filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_QWEN3VL_VISION_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-qwen3vl-filter-tensor-name (gethash "input" case)))
          (expected (gethash "expected" case)))
      (unless (if (eq expected :null) (null actual) (equal actual expected))
        (error "Qwen3VL vision-filter mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Qwen3VL vision filter parity: %d cases\n" count)))

;;; convert-qwen3vl-vision-filter-test.el ends here
