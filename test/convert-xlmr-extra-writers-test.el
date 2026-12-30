;;; convert-xlmr-extra-writers-test.el --- XLM-RoBERTa writer config parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-base)

(let* ((file (getenv "CONVERT_XLMR_EXTRA_WRITERS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((arch-names '(("BERT" . "bert") ("JINA_BERT_V3" . "jina-bert-v3")))
           (configs (nl-llm-convert-xlmr-extra-writer-configs
                     "dir/model.gguf" (gethash "names" case) (gethash "arch" case)
                     arch-names "little" t nil))
           (result (mapcar (lambda (config)
                             (list (nth 1 config) (nth 2 config) (nth 3 config)
                                   (if (nth 4 config) t :false)
                                   (if (nth 5 config) t :false))) configs))
           (expected (gethash "expected" case)))
      (unless (equal result expected)
        (error "XLM-RoBERTa writer config mismatch in %s: %S != %S"
               (gethash "name" case) result expected))
      (setq count (1+ count))))
  (princ (format "XLM-RoBERTa extra writer parity: %d cases\n" count)))
;;; convert-xlmr-extra-writers-test.el ends here
