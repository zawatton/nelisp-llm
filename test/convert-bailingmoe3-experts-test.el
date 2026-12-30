;;; convert-bailingmoe3-experts-test.el --- BailingMoeV3 expert parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_EXPERTS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((state (make-hash-table :test 'equal))
          (events (gethash "expected_events" case))
          (block-count 4)
          (n-experts (gethash "experts" case)))
      (cl-loop for input in (gethash "inputs" case)
               for expected in events do
               (let ((actual (nl-llm-convert-bailingmoe3-expert-step
                              state (gethash "data" input) (gethash "name" input)
                              2 block-count n-experts)))
                 (unless (and (= (length actual) (length expected))
                              (cl-loop for pair in actual for oracle in expected
                                       always (and (equal (car pair) (gethash "name" oracle))
                                                   (equal (cdr pair) (gethash "data" oracle)))))
                   (error "BailingMoeV3 expert collector mismatch in %s: %S != %S"
                          (gethash "name" case) actual expected))))
      (setq count (1+ count))))
  (princ (format "BailingMoeV3 expert collector parity: %d cases\n" count)))

;;; convert-bailingmoe3-experts-test.el ends here
