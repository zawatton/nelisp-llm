;;; convert-bailingmoe2-gguf-test.el --- BailingMoeV2 metadata parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE2_GGUF_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (partial (gethash "partial" case))
           (operations (nl-llm-convert-bailingmoe2-gguf-operations
                        hparams (if (eq partial :null) :missing partial)))
           (actual (mapcar (lambda (operation)
                             (cons (symbol-name (car operation)) (cdr operation))) operations)))
      (unless (equal actual (gethash "expected" case))
        (error "BailingMoeV2 GGUF mismatch in %s: %S != %S"
               (gethash "name" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "BailingMoeV2 GGUF metadata parity: %d cases\n" count)))
;;; convert-bailingmoe2-gguf-test.el ends here
