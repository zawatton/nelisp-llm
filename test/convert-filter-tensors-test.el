;;; convert-filter-tensors-test.el --- tensor filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FILTER_TENSORS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((name (gethash "input" case))
           (expected (gethash "expected" case))
           (actual (nl-llm-convert-filter-text-tensor-name name)))
      (unless (equal actual (if (eq expected :null) nil expected))
        (setq failed (1+ failed))
        (when (< failed 6)
          (princ (format "tensor filter mismatch for %S: expected %S got %S\n"
                         name expected actual))))))
  (when (> failed 0) (error "%d tensor filter cases failed" failed))
  (princ (format "TextModel tensor filter parity: %d cases\n" (length cases))))
;;; convert-filter-tensors-test.el ends here
