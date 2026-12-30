;;; convert-force-quant-test.el --- forced quantization parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_FORCE_QUANT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((bid (gethash "bid" case))
           (actual (nl-llm-convert-tensor-force-quant
                    (gethash "architecture" case) (gethash "name_key" case)
                    (gethash "new_name" case) (unless (eq bid :null) bid)
                    (gethash "n_dims" case) (gethash "preserved" case)
                    (gethash "dequantized" case)
                    (eq (gethash "as_q8" case) t)))
           (expected (or (gethash "expected" case) :false)))
      (unless (equal actual expected)
        (error "force-quant mismatch in %s: %S / %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "ModelBase forced-quant parity: %d cases\n" count)))

;;; convert-force-quant-test.el ends here
