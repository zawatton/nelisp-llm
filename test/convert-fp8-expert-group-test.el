;;; convert-fp8-expert-group-test.el --- FP8 expert group parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_EXPERT_GROUP_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-fp8-expert-group-plan
                    (gethash "names" case)
                    (mapcar (lambda (entry)
                              (cons (car entry) (intern (cadr entry))))
                            (gethash "dtypes" case))
                    (gethash "scaled" case)
                    (mapcar (lambda (entry) (cons (car entry) (cadr entry)))
                            (gethash "candidates" case))
                    (gethash "preserved" case)))
           (expected (gethash "expected" case))
           (actual-json (list (cons "candidates" (sort (copy-sequence (plist-get actual :candidates)) #'string<))
                              (cons "preserved" (sort (copy-sequence (plist-get actual :preserved)) #'string<))
                              (cons "dequantized" (sort (copy-sequence (plist-get actual :dequantized)) #'string<)))))
      (unless (equal (gethash "candidates" expected) (cdr (assoc "candidates" actual-json)))
        (error "FP8 expert candidates mismatch in %s: %S / %S"
               (gethash "name" case) (cdr (assoc "candidates" actual-json))
               (gethash "candidates" expected)))
      (unless (equal (gethash "preserved" expected) (cdr (assoc "preserved" actual-json)))
        (error "FP8 expert preserved mismatch in %s: %S / %S"
               (gethash "name" case) (cdr (assoc "preserved" actual-json))
               (gethash "preserved" expected)))
      (unless (equal (gethash "dequantized" expected) (cdr (assoc "dequantized" actual-json)))
        (error "FP8 expert dequantized mismatch in %s: %S / %S"
               (gethash "name" case) (cdr (assoc "dequantized" actual-json))
               (gethash "dequantized" expected)))
      (setq count (1+ count))))
  (princ (format "FP8 expert-group parity: %d cases\n" count)))
;;; convert-fp8-expert-group-test.el ends here
