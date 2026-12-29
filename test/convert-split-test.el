;;; convert-split-test.el --- split-size reference parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_SPLIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false)))
       (failed 0))
  (dolist (case cases)
    (let* ((input (gethash "input" case))
          (expected-ok (eq (gethash "ok" case) t))
          (expected (if expected-ok (gethash "value" case)
                      (gethash "error" case))))
      (condition-case error-data
          (let ((actual (nl-llm-convert-split-size-bytes input)))
            (unless (and expected-ok (= actual expected))
              (setq failed (1+ failed))
              (princ (format "split size mismatch %S expected %S got %S\n"
                             input expected actual))))
        (error
         (unless (and (not expected-ok)
                      (equal (error-message-string error-data) expected))
           (setq failed (1+ failed))
           (princ (format "split size error mismatch %S expected %S got %S\n"
                          input expected (error-message-string error-data))))))))
  (when (> failed 0) (error "%d split-size cases failed" failed))
  (princ (format "split size parity: %d cases\n" (length cases))))
;;; convert-split-test.el ends here
