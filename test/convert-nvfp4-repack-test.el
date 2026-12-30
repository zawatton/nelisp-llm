;;; convert-nvfp4-repack-test.el --- NVFP4 repack parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_REPACK_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((mapping-table (make-hash-table :test 'equal))
           (_ (puthash (gethash "tensor_name" case)
                       (cons "ATTN_Q" (gethash "mapped_name" case)) mapping-table))
           (mapping (nl-llm-convert-tensor-map--make :mapping mapping-table))
           (plan (nl-llm-convert-nvfp4-repack-plan
                  mapping (gethash "tensor_name" case) (gethash "weight" case)
                  (gethash "scale" case) (gethash "scale2" case)
                  (gethash "input_scale" case)))
           (actual (append
                    (list (append (list "add_tensor" (nth 0 (car plan))
                                        (nth 1 (car plan))) (list (nth 2 (car plan))))
                          (list "tag_prec_a4" (car (nth 1 plan)) (cadr (nth 1 plan))))
                    (let ((writes nil))
                      (dolist (entry (cddr plan))
                        (unless (eq entry :null)
                          (push (list "add_tensor" (car entry) (cadr entry)) writes)))
                      (nreverse writes))))
           (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "NVFP4 repack mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "NVFP4 repack parity: %d cases\n" count)))
;;; convert-nvfp4-repack-test.el ends here
