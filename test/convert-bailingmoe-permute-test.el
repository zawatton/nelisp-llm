;;; convert-bailingmoe-permute-test.el --- BailingMoe tensor parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAILINGMOE_PERMUTE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((kv (gethash "n_head_kv" case))
           (actual (nl-llm-convert-bailingmoe-permute
                    (gethash "weights" case) (gethash "n_head" case)
                    (unless (eq kv :null) kv))))
      (unless (and (equal actual (gethash "expected" case))
                   (equal (nl-llm-convert-bailingmoe-vocab-operations)
                          (list (list 'set_vocab_gpt2)))
                   (equal (gethash "vocab_calls" case) '("set_vocab_gpt2")))
        (error "BailingMoe permutation/vocabulary mismatch in %s"
               (gethash "name" case)))
      (setq count (1+ count))))
  (princ (format "BailingMoe permutation parity: %d cases\n" count)))
;;; convert-bailingmoe-permute-test.el ends here
