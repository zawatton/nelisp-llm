;;; convert-fp8-channel-fallback-test.el --- FP8 channel fallback parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_FP8_CHANNEL_FALLBACK_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (if (eq (gethash "transformed" case) :null)
                      (nl-llm-convert-fp8-channel-scale-fallback-p
                       :none (gethash "new_names" case))
                    (nl-llm-convert-fp8-channel-scale-fallback-p
                     (gethash "transformed" case) (gethash "new_names" case))))
          (expected (eq (gethash "expected" case) t)))
      (unless (eq (and actual t) expected)
        (error "FP8 channel fallback mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "FP8 channel-scale fallback parity: %d cases\n" count)))
;;; convert-fp8-channel-fallback-test.el ends here
