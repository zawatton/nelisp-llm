;;; convert-nvfp4-compressed-names-test.el --- NVFP4 renaming parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_COMPRESSED_NAMES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((plan (nl-llm-convert-nvfp4-compressed-name-plan
                  (gethash "names" case)))
           (actual (mapcar (lambda (entry)
                             (list (car entry)
                                   (if (eq (nth 2 entry) t) "inverse" "plain")
                                   (cadr entry)))
                           plan))
           (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "NVFP4 compressed rename mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "NVFP4 compressed-name parity: %d cases\n" count)))
;;; convert-nvfp4-compressed-names-test.el ends here
