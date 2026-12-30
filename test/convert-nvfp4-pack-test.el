;;; convert-nvfp4-pack-test.el --- NVFP4 packed-byte parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_PACK_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-nvfp4-pack
                   (gethash "weight" case) (gethash "scale" case)))
          (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "NVFP4 byte packing mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "NVFP4 byte packing parity: %d cases\n" count)))
;;; convert-nvfp4-pack-test.el ends here
