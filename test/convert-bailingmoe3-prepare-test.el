;;; convert-bailingmoe3-prepare-test.el --- BailingMoeV3 prepare_tensors parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_PREPARE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((expert-layers (gethash "experts" case))
           (actual (condition-case err
                       (progn
                         (unless (eq expert-layers :null)
                           (nl-llm-convert-bailingmoe3-prepare-tensors expert-layers))
                         "ok")
                     (error (error-message-string err)))))
      (unless (equal actual (gethash "expected" case))
        (error "BailingMoeV3 prepare_tensors mismatch in %s: %S" (gethash "name" case) actual))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 prepare_tensors parity: %d cases\n" count)))

;;; convert-bailingmoe3-prepare-test.el ends here
