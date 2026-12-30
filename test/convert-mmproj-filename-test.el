;;; convert-mmproj-filename-test.el --- Mmproj output path parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_MMPROJ_FILENAME_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (nl-llm-convert-mmproj-output-filename
                        (gethash "fname" case) (gethash "directory" case)
                        (gethash "ftype" case) (gethash "model" case)
                        (gethash "base" case) (gethash "finetune" case)
                        (gethash "version" case))
                     (error (list :error (error-message-string err)))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (and (eq (car-safe actual) :error)
                       (string-prefix-p (car (split-string expected-error ":"))
                                        (cadr actual)))
            (error "Mmproj filename error mismatch in %s: %S / %s"
                   (gethash "name" case) actual expected-error))
        (unless (equal actual (gethash "expected" case))
          (error "Mmproj filename mismatch in %s: %S / %S"
                 (gethash "name" case) actual (gethash "expected" case))))
      (setq count (1+ count))))
  (princ (format "Mmproj filename parity: %d cases\n" count)))

;;; convert-mmproj-filename-test.el ends here
