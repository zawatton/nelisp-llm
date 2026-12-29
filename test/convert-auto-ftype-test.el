;;; convert-auto-ftype-test.el --- automatic output type parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_AUTO_FTYPE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((summaries (mapcar (lambda (pair) (cons (car pair) (cadr pair)))
                              (gethash "summaries" case)))
           (actual (nl-llm-convert-detect-auto-ftype
                    (gethash "file_type" case) summaries)))
      (unless (equal actual (gethash "result" case))
        (error "auto file type case %s differs: expected %S got %S"
               (gethash "name" case) (gethash "result" case) actual))
      (setq count (1+ count))))
  (princ (format "automatic output type parity: %d cases\n" count)))

;;; convert-auto-ftype-test.el ends here
