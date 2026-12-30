;;; convert-baichuan-permute-test.el --- Baichuan helper parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_BAICHUAN_PERMUTE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((method (gethash "method" case))
           (n-kv (gethash "n_kv_head" case))
           (actual
            (cond
             ((equal method "_reverse_hf_permute")
              (nl-llm-convert-baichuan-reverse-hf-permute
               (gethash "weights" case) (gethash "n_head" case)
               (unless (eq n-kv :null) n-kv)))
             ((equal method "_reverse_hf_permute_part")
              (nl-llm-convert-baichuan-reverse-hf-permute-part
               (gethash "weights" case) (gethash "n_part" case)
               (gethash "n_head" case) (unless (eq n-kv :null) n-kv)))
             (t (nl-llm-convert-baichuan-reverse-hf-part
                 (gethash "weights" case) (gethash "n_part" case)))))
           (expected (gethash "expected" case)))
      (unless (equal actual expected)
        (error "Baichuan permutation mismatch in %s: %S != %S"
               (gethash "name" case) actual expected))
      (setq count (1+ count))))
  (princ (format "Baichuan permutation parity: %d cases\n" count)))
;;; convert-baichuan-permute-test.el ends here
