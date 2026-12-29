;;; convert-special-vocab-merges-test.el --- merges.txt parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_SPECIAL_VOCAB_MERGES_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (failed 0))
  (dolist (case cases)
    (let* ((path (make-temp-file "nl-llm-merges-"))
           (contents (gethash "contents" case))
           (vocab (nl-llm-convert-special-vocab-create))
           (found nil)
           (expected (gethash "expected" case)))
      (unwind-protect
          (progn
            (delete-file path)
            (unless (eq contents :null)
              (with-temp-file path (insert contents)))
            (setq found (nl-llm-convert-special-vocab-load-merges-file vocab path))
            (let ((wanted (gethash "merges" expected))
                  (actual (nl-llm-convert-special-vocab-merges vocab)))
              (unless (and (eq found (gethash "found" expected)) (equal actual wanted))
                (setq failed (1+ failed))
                (when (< failed 6)
                  (princ (format "Merges mismatch %S expected=%S actual=%S found=%S\n"
                                 (gethash "source" case) expected actual found))))))
        (when (file-exists-p path) (delete-file path)))))
  (when (> failed 0) (error "%d merges.txt cases failed" failed))
  (princ (format "SpecialVocab merges.txt parity: %d cases\n" (length cases))))
;;; convert-special-vocab-merges-test.el ends here
