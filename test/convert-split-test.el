;;; convert-split-test.el --- split-size reference parity -*- lexical-binding: t; -*-
(require 'json)
(require 'subr-x)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_SPLIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false)))
       (failed 0) (rows nil))
  (dolist (case cases)
    (let* ((input (gethash "input" case))
          (expected-ok (eq (gethash "ok" case) t))
          (expected (if expected-ok (gethash "value" case)
                      (gethash "error" case)))
          (actual-display nil)
          (expected-display (if expected-ok (format "%s bytes" expected)
                              (concat "error: " expected))))
      (condition-case error-data
          (let ((actual (nl-llm-convert-split-size-bytes input)))
            (setq actual-display (format "%s bytes" actual))
            (unless (and expected-ok (= actual expected))
              (setq failed (1+ failed))
              (princ (format "split size mismatch %S expected %S got %S\n"
                             input expected actual))))
        (error
         (setq actual-display (concat "error: " (error-message-string error-data)))
         (unless (and (not expected-ok)
                      (equal (error-message-string error-data) expected))
           (setq failed (1+ failed))
           (princ (format "split size error mismatch %S expected %S got %S\n"
                          input expected (error-message-string error-data))))))
      (when (equal (gethash "source" case) "hand")
        (push (format "| `%s` | `%s` | `%s` | %s |\n"
                      (replace-regexp-in-string "|" "\\|" input t t)
                      (replace-regexp-in-string "|" "\\|" expected-display t t)
                      (replace-regexp-in-string "|" "\\|" actual-display t t)
                      (if (equal expected-display actual-display) "pass" "FAIL"))
              rows))))
  (when (> failed 0) (error "%d split-size cases failed" failed))
  (when-let* ((table-file (getenv "CONVERT_SPLIT_TABLE")))
    (with-temp-file table-file
      (insert "# Hand reference cases: split size\n\n")
      (insert "Each row comes from the b13726 `split_str_to_n_bytes` behavior and was compared with the Lisp port.\n\n")
      (insert "| Input | b13726 result | Lisp result | Comparison |\n")
      (insert "| --- | --- | --- | --- |\n")
      (dolist (row (nreverse rows)) (insert row))))
  (princ (format "split size parity: %d cases\n" (length cases))))
;;; convert-split-test.el ends here
