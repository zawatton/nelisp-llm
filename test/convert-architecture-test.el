;;; convert-architecture-test.el --- base architecture parity -*- lexical-binding: t; -*-

(require 'nl-llm-convert-base)
(require 'json)

(let* ((root (getenv "CONVERT_ARCH_CASE_DIR"))
       (cases-file (expand-file-name "architecture-cases.json" root))
       (cases (with-temp-buffer
                (insert-file-contents cases-file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (hparams (gethash "hparams" case))
           (model-type (intern (gethash "model_type" case)))
           (expected-error (gethash "error" case))
           (actual-error nil)
           (actual (condition-case err
                       (nl-llm-convert-get-model-architecture hparams model-type)
                     (error (setq actual-error (error-message-string err)) nil))))
      (if expected-error
          (unless (equal expected-error actual-error)
            (error "Architecture case %s error differs: expected %S got %S"
                   name expected-error actual-error))
        (unless (equal (gethash "result" case) actual)
          (error "Architecture case %s differs: expected %S got %S"
                 name (gethash "result" case) actual)))
      (setq count (1+ count))))
  (princ (format "architecture parity: %d cases\n" count)))

;;; convert-architecture-test.el ends here
