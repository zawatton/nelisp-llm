;;; convert-bailingmoe3-gguf-test.el --- BailingMoeV3 GGUF parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (no-mtp (gethash "no_mtp" case))
           (operations nil)
           (actual-error nil))
      (condition-case error-data
          (setq operations (nl-llm-convert-bailingmoe3-gguf-operations
                            hparams (gethash "block_count" case)
                            (eq no-mtp t)))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "BailingMoeV3 error mismatch in %s: %S != %S"
                     (gethash "name" case) actual-error expected-error))
          (let ((actual (mapcar (lambda (operation)
                                  (cons (symbol-name (car operation)) (cdr operation))) operations)))
            (unless (and (equal actual (gethash "expected" case))
                         (= (gethash "num_key_value_heads" hparams) 1))
              (error "BailingMoeV3 GGUF mismatch in %s" (gethash "name" case))))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 GGUF metadata parity: %d cases\n" count)))
;;; convert-bailingmoe3-gguf-test.el ends here
