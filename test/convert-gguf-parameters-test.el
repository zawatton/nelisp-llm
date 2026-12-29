;;; convert-gguf-parameters-test.el --- common GGUF parameters parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_GGUF_PARAMETERS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((input (gethash "input" case))
           (expected (gethash "expected" case))
           (expected-ok (eq (gethash "ok" expected) t))
           (actual nil) (actual-error nil))
      (condition-case error-data
          (setq actual
                (mapcar (lambda (operation)
                          (list (symbol-name (car operation)) (cdr operation)))
                        (nl-llm-convert-text-gguf-operations
                         (gethash "hparams" input)
                         (gethash "blocks" input)
                         (gethash "rope" input)
                         (gethash "file_type" input))))
        (error (setq actual-error (error-message-string error-data))))
      (unless (if expected-ok
                  (equal actual (gethash "calls" expected))
                (and actual-error (equal actual-error (gethash "error" expected))))
        (setq failed (1+ failed))
        (when (< failed 6)
          (princ (format "GGUF parameters mismatch %S expected=%S actual=%S error=%S\n"
                         (gethash "source" case) expected actual actual-error))))))
  (when (> failed 0) (error "%d GGUF parameter cases failed" failed))
  (princ (format "TextModel GGUF parameter parity: %d cases\n" (length cases))))
;;; convert-gguf-parameters-test.el ends here
