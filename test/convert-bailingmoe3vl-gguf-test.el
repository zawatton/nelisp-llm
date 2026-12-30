;;; convert-bailingmoe3vl-gguf-test.el --- BailingMoeV3VL metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual nil) (actual-error nil))
      (condition-case error-data
          (setq actual (nl-llm-convert-bailingmoe3vl-gguf-operations (gethash "hparams" case)))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "BailingMoeV3VL error mismatch in %s: %S != %S"
                     (gethash "name" case) actual-error expected-error))
          (let ((normalized (mapcar (lambda (operation)
                                      (cons (symbol-name (car operation)) (cdr operation))) actual)))
            (unless (equal normalized (gethash "expected" case))
              (error "BailingMoeV3VL metadata mismatch in %s" (gethash "name" case))))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL rope-section parity: %d cases\n" count)))
;;; convert-bailingmoe3vl-gguf-test.el ends here
