;;; convert-fp8-merge-expert-scales-test.el --- FP8 expert scale merge -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_MERGE_EXPERT_SCALES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case error-data
                (nl-llm-convert-fp8-merge-expert-scale-arrays
                 (gethash "entries" case))
              (error (list :error (error-message-string error-data)))))
           (expected (gethash "expected" case)))
      (if (hash-table-p expected)
          (unless (equal (plist-get actual :error) (gethash "error" expected))
            (error "FP8 expert-scale merge error mismatch in %s: %S / %S"
                   (gethash "name" case) actual expected))
        (unless (equal actual expected)
          (error "FP8 expert-scale merge mismatch in %s: %S / %S"
                 (gethash "name" case) actual expected)))
      (setq count (1+ count))))
  (princ (format "FP8 expert-scale merge parity: %d cases\n" count)))
;;; convert-fp8-merge-expert-scales-test.el ends here
