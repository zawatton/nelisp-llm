;;; convert-nvfp4-flush-test.el --- NVFP4 expert flush parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_FLUSH_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let* ((merged-name
            (format "model.layers.%d.mlp.experts.%s.weight"
                    (gethash "bid" case) (gethash "projection" case)))
           (mapping-table (make-hash-table :test 'equal))
           (_ (puthash merged-name (cons "FFN_GATE_EXP" (gethash "mapped" case)) mapping-table))
           (tensor-map (nl-llm-convert-tensor-map--make :mapping mapping-table))
           (plan (nl-llm-convert-nvfp4-flush-expert-plan
                  tensor-map (gethash "bid" case) (gethash "projection" case)
                  (gethash "source_name" case) (gethash "blocks" case)
                  (gethash "scales" case) (gethash "input_scales" case)))
           (actual
            (append
             (list (list "add_tensor" (car (car plan)) (cadr (car plan)) (nth 2 (car plan)))
                   (list "tag_prec_a4" (car (nth 1 plan)) (cadr (nth 1 plan))))
             (let (writes)
               (dolist (entry (cddr plan))
                 (unless (eq entry :null)
                   (push (list "add_tensor" (car entry) (cadr entry) nil) writes)))
               (nreverse writes))))
           (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "NVFP4 expert flush mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (unless (equal (gethash "remaining" case) '(0 0 0 0 0))
        (error "NVFP4 expert flush state was not emptied in %s" (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "NVFP4 expert flush parity: %d cases\n" count)))
;;; convert-nvfp4-flush-test.el ends here
