;;; convert-bailingmoe3-kv-b-test.el --- BailingMoeV3 kv_b_proj parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_KV_B_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((actual (condition-case _err
                      (nl-llm-convert-bailingmoe3-kv-b-proj
                       (gethash "input" case) 2 (gethash "heads" case)
                       (gethash "v" case) (gethash "nope" case))
                    (error :error))))
      (if (gethash "expected_error" case)
          (unless (eq actual :error)
            (error "BailingMoeV3 kv_b_proj expected source error in %s" (gethash "name" case)))
        (let ((expected (gethash "expected" case)))
          (unless (and (= (length actual) 2)
                       (cl-loop for pair in actual for oracle in expected
                                always (and (equal (car pair) (gethash "name" oracle))
                                            (equal (cdr pair) (gethash "data" oracle)))))
            (error "BailingMoeV3 kv_b_proj mismatch in %s" (gethash "name" case)))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 kv_b_proj parity: %d cases\n" count)))

;;; convert-bailingmoe3-kv-b-test.el ends here
