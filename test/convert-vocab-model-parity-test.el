;;; convert-vocab-model-parity-test.el --- vocab model tokenizer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-gguf)
(require 'nl-llm-vocab)

(let* ((file (getenv "CONVERT_VOCAB_MODEL_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (cache (make-hash-table :test 'equal))
       (count 0))
  (dolist (case cases)
    (let* ((path (gethash "model" case))
           (vocab (or (gethash path cache)
                      (let* ((gguf (nl-llm-gguf-open path))
                             (loaded (nl-llm-vocab-from-gguf-metadata
                                      (lambda (key) (nl-llm-gguf-get gguf key)))))
                        (puthash path loaded cache)
                        loaded)))
           (actual (append (nl-llm-vocab-encode vocab (gethash "text" case)) nil)))
      (unless (equal actual (gethash "ids" case))
        (error "tokenizer parity mismatch (%s, %s): expected %S got %S"
               path (gethash "source" case) (gethash "ids" case) actual)))
    (setq count (1+ count)))
  (princ (format "cross-model tokenizer parity: %d cases across %d vocabularies\n"
                 count (hash-table-count cache))))
;;; convert-vocab-model-parity-test.el ends here
