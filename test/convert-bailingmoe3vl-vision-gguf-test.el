;;; convert-bailingmoe3vl-vision-gguf-test.el --- vision metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_VISION_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual nil) (actual-error nil))
      (condition-case error-data
          (setq actual
                (mapcar (lambda (operation)
                          (cons (symbol-name (car operation)) (cdr operation)))
                        (nl-llm-convert-bailingmoe3vl-vision-gguf-operations
                         (gethash "vision" case) (gethash "global" case))))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "BailingMoeV3VL vision error mismatch in %s"
                     (gethash "name" case)))
          (unless (equal actual (gethash "expected" case))
            (error "BailingMoeV3VL vision metadata mismatch in %s"
                   (gethash "name" case)))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL vision metadata parity: %d cases\n" count)))
;;; convert-bailingmoe3vl-vision-gguf-test.el ends here
