;;; convert-bailingmoe3vl-vision-filter-test.el --- vision filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_VISION_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual nil) (actual-error nil))
      (condition-case error-data
          (setq actual (nl-llm-convert-bailingmoe3vl-vision-filter-name
                        (gethash "tensor" case)))
        (error (setq actual-error (error-message-string error-data))))
      (let ((expected-error (gethash "expected_error" case))
            (expected (gethash "expected" case)))
        (if expected-error
            (unless (string-prefix-p expected-error actual-error)
              (error "BailingMoeV3VL filter error mismatch in %s"
                     (gethash "name" case)))
          (unless (equal actual (unless (eq expected :null) expected))
            (error "BailingMoeV3VL filter mismatch in %s: %S != %S"
                   (gethash "name" case) actual expected))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL vision filter parity: %d cases\n" count)))
;;; convert-bailingmoe3vl-vision-filter-test.el ends here
