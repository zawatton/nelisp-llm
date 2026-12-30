;;; convert-bailingmoe3-vocab-test.el --- BailingMoeV3 vocab delegation parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE3_VOCAB_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (unless (and (equal (nl-llm-convert-bailingmoe3-vocab-operations)
                        '((set_vocab_gpt2)))
                 (equal (gethash "calls" case) '("gpt2"))
                 (eq (gethash "returns_none" case) t))
      (error "BailingMoeV3 set_vocab mismatch in %s" (gethash "name" case)))
    (setq count (1+ count)))
  (princ (format "BailingMoeV3 set_vocab parity: %d cases\n" count)))

;;; convert-bailingmoe3-vocab-test.el ends here
