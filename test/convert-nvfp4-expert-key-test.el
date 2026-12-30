;;; convert-nvfp4-expert-key-test.el --- NVFP4 expert name parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_EXPERT_KEY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-nvfp4-expert-key (gethash "name" case))))
      (unless (equal actual (gethash "expected" case))
        (error "NVFP4 expert key mismatch in %s: %S != %S"
               (gethash "label" case) actual (gethash "expected" case)))
      (setq count (1+ count))))
  (princ (format "NVFP4 expert key parity: %d cases\n" count)))
;;; convert-nvfp4-expert-key-test.el ends here
