;;; convert-bailingmoe3-index-test.el --- BailingMoeV3 index boundary parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_INDEX_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (make-hash-table :test 'equal))
           (layers (gethash "layers" case))
           (remote (gethash "remote" case))
           (actual (progn
                     (puthash "num_hidden_layers" layers hparams)
                     (nl-llm-convert-bailingmoe3-index-tensors hparams remote))))
      (unless (equal actual (list (gethash "expected_main" case)
                                  (gethash "expected_parent" case)))
        (error "BailingMoeV3 index_tensors mismatch in %s: %S versus %S"
               (gethash "name" case) actual
               (list (gethash "expected_main" case) (gethash "expected_parent" case))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 index_tensors parity: %d cases\n" count)))

;;; convert-bailingmoe3-index-test.el ends here
