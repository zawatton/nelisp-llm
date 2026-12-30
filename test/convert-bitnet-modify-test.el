;;; convert-bitnet-modify-test.el --- BitNet tensor dispatch parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BITNET_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((bid (gethash "bid" case))
           (actual (if (or (eq bid :null) (null bid)) nil bid))
           (quantize (nl-llm-convert-bitnet-should-quantize-p
                      (gethash "mapped_name" case) actual))
           (expected (gethash "expected_quantize" case)))
      (unless (eq (not (null quantize)) (not (eq expected :false)))
        (error "BitNet modify_tensors dispatch mismatch in %s: %S != %S"
               (gethash "name" case) quantize expected))
      (setq count (1+ count))))
  (princ (format "BitNet modify_tensors dispatch parity: %d cases\n" count)))
;;; convert-bitnet-modify-test.el ends here
