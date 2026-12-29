;;; convert-prefix-filename-test.el --- filename prefix parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_PREFIX_FILENAME_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table)))
       (failed 0))
  (dolist (case cases)
    (let* ((path (gethash "path" case))
           (prefix (gethash "prefix" case))
           (expected (gethash "expected" case))
           (actual (nl-llm-convert-add-prefix-to-filename path prefix)))
      (unless (equal actual expected)
        (setq failed (1+ failed))
        (when (< failed 6)
          (princ (format "filename prefix mismatch %S: expected %S got %S\n"
                         path expected actual))))))
  (when (> failed 0) (error "%d filename prefix cases failed" failed))
  (princ (format "filename prefix parity: %d cases\n" (length cases))))
;;; convert-prefix-filename-test.el ends here
