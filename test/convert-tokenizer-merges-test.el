;;; convert-tokenizer-merges-test.el --- tokenizer merges parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_TOKENIZER_MERGES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (enabled (gethash "load_merges" case))
           (vocab (nl-llm-convert-special-vocab-create))
           (model (make-hash-table :test 'equal))
           (actual-error nil))
      (setf (nl-llm-convert-special-vocab-load-merges vocab) enabled)
      (puthash "merges" (gethash "merges_input" case) model)
      (condition-case error-data
          (nl-llm-convert-special-vocab-load-tokenizer-merges vocab model)
        (error (setq actual-error (error-message-string error-data))))
      (let ((actual (nl-llm-convert-special-vocab-merges vocab)))
        (unless (and (if (eq (gethash "ok" expected) t)
                         (null actual-error)
                       (equal actual-error (gethash "error" expected)))
                     (equal actual (gethash "merges" expected)))
          (setq failed (1+ failed))
          (when (< failed 6)
            (princ (format "Tokenizer merges mismatch %S expected=%S actual=%S error=%S\n"
                           (gethash "source" case) expected actual actual-error)))))))
  (when (> failed 0) (error "%d tokenizer merge cases failed" failed))
  (princ (format "Tokenizer merges parity: %d cases\n" (length cases))))
;;; convert-tokenizer-merges-test.el ends here
