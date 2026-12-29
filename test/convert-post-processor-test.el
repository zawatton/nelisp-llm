;;; convert-post-processor-test.el --- post-processor parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(defun convert-post-processor-test-map-equal (expected actual)
  (and (= (hash-table-count expected) (if actual (hash-table-count actual) 0))
       (let ((same t) (missing (make-symbol "missing")))
         (maphash (lambda (key value)
                    (unless (and actual (not (eq (gethash key actual missing) missing))
                                 (equal (gethash key actual) value))
                      (setq same nil))) expected)
         same)))

(let* ((file (getenv "CONVERT_POST_PROCESSOR_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((vocab (nl-llm-convert-special-vocab-create (gethash "limit" case)))
           (config (gethash "config" case))
           (post (gethash "post" case)))
      (setf (nl-llm-convert-special-vocab-special-token-types vocab) (gethash "types" case))
      (nl-llm-convert-special-vocab-apply-basic-post-processor vocab post config)
      (when (and (hash-table-p config) (> (hash-table-count config) 0))
        (nl-llm-convert-special-vocab-apply-tokenizer-config
         vocab config (gethash "added" case)))
      (let ((expected (gethash "expected" case)))
        (unless (and (convert-post-processor-test-map-equal
                      (gethash "ids" expected)
                      (nl-llm-convert-special-vocab-special-token-ids vocab))
                     (convert-post-processor-test-map-equal
                      (gethash "add" expected)
                      (nl-llm-convert-special-vocab-add-special-token vocab)))
          (setq failed (1+ failed))
          (when (< failed 6)
            (princ (format "Post-processor mismatch %S expected=%S ids=%S add=%S\n"
                           (gethash "source" case) expected
                           (nl-llm-convert-special-vocab-special-token-ids vocab)
                           (nl-llm-convert-special-vocab-add-special-token vocab))))))))
  (when (> failed 0) (error "%d post-processor cases failed" failed))
  (princ (format "Post-processor parity: %d cases\n" (length cases))))
;;; convert-post-processor-test.el ends here
