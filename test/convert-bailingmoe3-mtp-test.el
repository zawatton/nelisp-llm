;;; convert-bailingmoe3-mtp-test.el --- BailingMoeV3 MTP filename parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_MTP_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((field (lambda (key) (gethash key case :null)))
           (stem (nl-llm-convert-gguf-naming-convention
                  (funcall field "model") (funcall field "base") (funcall field "finetune")
                  (funcall field "version") nil
                  (let* ((ftype (gethash "ftype" case)) (at (string-match "_" ftype)))
                    (if at (substring ftype (1+ at)) "")) nil))
           (actual (nl-llm-convert-bailingmoe3-mtp-output-path
                    (gethash "path" case) (gethash "dir" case) (gethash "mtp_only" case)
                    (gethash "ftype" case) (funcall field "model") (funcall field "base")
                    (funcall field "finetune") (funcall field "version")
                    (file-name-directory (gethash "path" case)))))
      (unless (and (equal stem (gethash "expected_stem" case))
                   (equal actual (gethash "expected_path" case)))
        (error "BailingMoeV3 MTP naming mismatch in %s: %S %S"
               (gethash "name" case) stem actual))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 MTP filename parity: %d cases\n" count)))

;;; convert-bailingmoe3-mtp-test.el ends here
