;;; convert-token-look-special-test.el --- special token shape parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_TOKEN_LOOK_SPECIAL_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((kind (gethash "kind" case))
           (token (if (equal kind "str")
                      (gethash "text" case)
                    (apply #'unibyte-string (gethash "bytes" case))))
           (actual (if (nl-llm-convert-token-look-special-p token) t :false))
           (expected (gethash "expected" case)))
      (unless (eq actual expected)
        (setq failed (1+ failed))
        (when (< failed 6)
          (princ (format "Special-token shape mismatch %S %S: %S != %S\n"
                         (gethash "source" case) kind actual expected))))))
  (when (> failed 0) (error "%d token-shape cases failed" failed))
  (princ (format "Special-token shape parity: %d cases\n" (length cases))))
;;; convert-token-look-special-test.el ends here
