;;; convert-bailingmoe3vl-vision-init-test.el --- vision init parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_VISION_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((vision (gethash "vision" case))
           (actual (condition-case _err
                       (nl-llm-convert-bailingmoe3vl-vision-init vision)
                     (error (error-message-string _err))))
           (expected-error (gethash "expected_error" case)))
      (if expected-error
          (unless (string-prefix-p expected-error actual)
            (error "BailingMoeV3VL vision init error mismatch in %s" (gethash "name" case)))
        (unless (= actual (gethash "expected" case))
          (error "BailingMoeV3VL vision init mismatch in %s" (gethash "name" case))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL vision init parity: %d cases\n" count)))

;;; convert-bailingmoe3vl-vision-init-test.el ends here
