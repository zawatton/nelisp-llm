;;; convert-bailingmoe3-init-test.el --- BailingMoeV3 init parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_INIT_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((hparams (make-hash-table :test 'equal)))
      (puthash "num_hidden_layers" (gethash "layers" case) hparams)
      (let ((nextn (gethash "nextn" case)))
        (unless (eq nextn :null) (puthash "num_nextn_predict_layers" nextn hparams)))
      (let* ((block-count (nl-llm-convert-bailingmoe3-block-count
                           hparams (gethash "no_mtp" case)))
             (map-call (car (gethash "map_calls" case))))
        (unless (and (= block-count (gethash "expected" case))
                     (equal (car map-call) "BAILINGMOE3")
                     (= (cadr map-call) block-count))
          (error "BailingMoeV3 init mismatch in %s" (gethash "name" case))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 init parity: %d cases\n" count)))
;;; convert-bailingmoe3-init-test.el ends here
