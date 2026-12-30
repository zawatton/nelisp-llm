;;; convert-nvfp4-generate-test.el --- NVFP4 generator parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_NVFP4_GENERATE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object nil)))
       (count 0))
  (dolist (case cases)
    (let* ((mapping-table (make-hash-table :test 'equal))
           (_ (maphash (lambda (name mapped)
                         (puthash name (cons "FFN_GATE" mapped) mapping-table))
                       (gethash "mapping" case)))
           (tensor-map (nl-llm-convert-tensor-map--make :mapping mapping-table))
           (plan (nl-llm-convert-nvfp4-generate-plan
                  tensor-map (gethash "records" case) (gethash "n_experts" case)))
           (actual-events (if (equal (car plan) "error") (nth 2 plan) (car plan)))
           (actual-remaining (if (equal (car plan) "error") (nth 3 plan) (cadr plan)))
           (actual-error (and (equal (car plan) "error") (cadr plan)))
           (normalized
            (mapcar (lambda (event)
                      (if (and (equal (car event) "add_tensor")
                               (equal (nth 3 event) "NVFP4"))
                          (list "add_tensor" (cadr event) "__NVFP4_BYTES__" "NVFP4")
                        event))
                    actual-events))
           (expected (gethash "expected" case)))
      (unless (and (equal normalized (gethash "events" expected))
                   (equal actual-remaining (gethash "remaining" expected))
                   (equal actual-error (gethash "error" expected)))
        (error "NVFP4 generate mismatch in %s: %S / %S / %S != %S"
               (gethash "label" case) normalized actual-remaining actual-error expected))
      (setq count (1+ count))))
  (princ (format "NVFP4 generation parity: %d cases\n" count)))
;;; convert-nvfp4-generate-test.el ends here
