;;; convert-model-map-test.el --- model module map parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_MODEL_MAP_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false)))
       (failed 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-ok (eq (gethash "ok" expected) t))
           (actual nil) (actual-error nil))
      (condition-case error-data
          (setq actual (nl-llm-convert-model-module
                        (gethash "name" case) (gethash "mmproj" case)))
        (error (setq actual-error (error-message-string error-data))))
      (unless (if expected-ok
                  (equal actual (gethash "module" expected))
                (equal actual-error (gethash "error" expected)))
        (setq failed (1+ failed))
        (when (< failed 6)
          (princ (format "model module mismatch %S expected=%S actual=%S error=%S\n"
                         case expected actual actual-error))))))
  (when (> failed 0) (error "%d model module cases failed" failed))
  (princ (format "model module map parity: %d cases\n" (length cases))))
;;; convert-model-map-test.el ends here
