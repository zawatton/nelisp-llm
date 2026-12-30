;;; convert-bitnet-quant-test.el --- BitNet tensor quantization parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(defun convert-bitnet-quant-test-close (actual expected)
  "Compare nested numeric ACTUAL and EXPECTED exactly, preserving shape."
  (if (listp expected)
      (and (listp actual) (= (length actual) (length expected))
           (cl-every #'identity
                     (cl-mapcar #'convert-bitnet-quant-test-close actual expected)))
    (and (numberp actual) (numberp expected) (= actual expected))))

(let* ((file (getenv "CONVERT_BITNET_QUANT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (nl-llm-convert-bitnet-weight-quant (gethash "weight" case)))
           (expected (gethash "expected" case)))
      (unless (convert-bitnet-quant-test-close actual expected)
        (error "BitNet weight_quant mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "BitNet weight_quant parity: %d cases\n" count)))
;;; convert-bitnet-quant-test.el ends here
