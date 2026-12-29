;;; convert-beam-filter-test.el --- Beam filter parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BEAM_FILTER_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-beam-filter-tensor-name
                   (gethash "tensor_name" case)))
          (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "Beam filter mismatch in %s for %s: %S != %S"
               (gethash "name" case) (gethash "tensor_name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Beam tensor filter parity: %d cases\n" count)))
;;; convert-beam-filter-test.el ends here
