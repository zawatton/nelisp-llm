;;; convert-bloom-gguf-test.el --- Bloom GGUF metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BLOOM_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual nil)
          (actual-error nil))
      (condition-case error-data
          (setq actual
                (mapcar (lambda (operation)
                          (cons (symbol-name (car operation)) (cdr operation)))
                        (nl-llm-convert-bloom-gguf-operations
                         (gethash "hparams" case) (gethash "block_count" case)
                         (gethash "file_type" case))))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "Bloom error mismatch in %s: %S != %S"
                     (gethash "name" case) actual-error expected-error))
          (unless (equal actual (gethash "expected" case))
            (error "Bloom GGUF mismatch in %s: %S != %S"
                   (gethash "name" case) actual (gethash "expected" case)))))
      (setq count (1+ count))))
  (princ (format "Bloom GGUF metadata parity: %d cases\n" count)))
;;; convert-bloom-gguf-test.el ends here
