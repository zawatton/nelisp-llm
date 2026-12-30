;;; convert-qwen3vl-vision-gguf-test.el --- Qwen3VL vision GGUF parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_QWEN3VL_VISION_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-qwen3vl-vision-gguf-operations
                        (gethash "audio" case) (gethash "vision" case)
                        (gethash "global" case) (gethash "deepstack" case))
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (string-prefix-p (car (split-string expected-error ":"))
                                        (cadr actual)))
            (error "Qwen3VL GGUF error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (let ((expected (gethash "expected" case)))
          (unless (and (= (length actual) (length expected))
                       (cl-loop for operation in actual for oracle in expected
                                always (and (equal (symbol-name (car operation))
                                                   (car oracle))
                                            (equal (cdr operation) (cdr oracle)))))
            (error "Qwen3VL GGUF operation mismatch in %s: %S / %S"
                   (gethash "name" case) actual expected))))
      (setq count (1+ count))))
  (princ (format "Qwen3VL vision GGUF parity: %d cases\n" count)))

;;; convert-qwen3vl-vision-gguf-test.el ends here
