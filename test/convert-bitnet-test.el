;;; convert-bitnet-test.el --- Bitnet method parity -*- lexical-binding: t; -*-
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BITNET_CASES"))
       (expected (with-temp-buffer
                   (insert-file-contents file)
                   (json-parse-buffer :array-type 'list :object-type 'hash-table
                                      :false-object :false :null-object :null)))
       (actual (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (nl-llm-convert-bitnet-operations))))
  (unless (equal actual expected)
    (error "Bitnet b13726 mismatch: %S != %S" actual expected))
  (princ "Bitnet b13726 method parity: 1 generated case\n"))
;;; convert-bitnet-test.el ends here
