;;; convert-bailingmoe3-attention-test.el --- BailingMoeV3 pattern parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_ATTENTION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((hparams (make-hash-table :test 'equal)))
      (puthash "num_hidden_layers" (gethash "layers" case) hparams)
      (puthash "layer_group_size" (gethash "group" case) hparams)
      (unless (eq (not (null (nl-llm-convert-bailingmoe3-is-full-attention-p
                             hparams (gethash "block" case))))
                  (not (eq (gethash "expected" case) :false)))
        (error "BailingMoeV3 pattern mismatch in %s" (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 attention pattern parity: %d cases\n" count)))
;;; convert-bailingmoe3-attention-test.el ends here
