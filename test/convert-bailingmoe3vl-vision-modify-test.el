;;; convert-bailingmoe3vl-vision-modify-test.el --- vision tensor modify parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3VL_VISION_MODIFY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((parent (lambda (data name _bid) (list (cons name data))))
           (actual (nl-llm-convert-bailingmoe3vl-vision-modify
                    (make-hash-table :test 'equal) (gethash "tensor" case)
                    (gethash "data" case) nil parent))
           (expected (gethash "expected" case)))
      (unless (and (= (length actual) (length expected))
                   (cl-loop for pair in actual for oracle in expected
                            always (and (equal (car pair) (gethash "name" oracle))
                                        (equal (cdr pair) (gethash "data" oracle)))))
        (error "BailingMoeV3VL vision modify mismatch in %s" (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3VL vision modify parity: %d cases\n" count)))

;;; convert-bailingmoe3vl-vision-modify-test.el ends here
