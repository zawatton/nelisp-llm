;;; convert-parts-test.el --- shard filename parity -*- lexical-binding: t; -*-

(require 'json)
(require 'nl-llm-convert-base)

(let* ((root (getenv "CONVERT_PARTS_CASE_DIR"))
       (cases-file (expand-file-name "parts-cases.json" root))
       (cases (with-temp-buffer
                (insert-file-contents cases-file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (directory (expand-file-name (gethash "directory" case) root))
           (actual (nl-llm-convert-model-part-names
                    directory (gethash "prefix" case) (gethash "suffix" case)))
           (expected (gethash "result" case)))
      (unless (equal expected actual)
        (error "model part names case %s differs: expected %S got %S"
               name expected actual))
      (setq count (1+ count))))
  (princ (format "model part names parity: %d cases\n" count)))

;;; convert-parts-test.el ends here
