;;; convert-bpe-encode-test.el --- GPT-2 BPE parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-gguf)
(require 'nl-llm-vocab)

(let* ((file (getenv "CONVERT_BPE_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (gguf (nl-llm-gguf-open "/tmp/llama-ref/src/models/ggml-vocab-gpt-2.gguf"))
       (vocab (nl-llm-vocab-from-gguf-metadata
               (lambda (key) (nl-llm-gguf-get gguf key))))
       (count 0))
  (dolist (case cases)
    (let ((actual (append (nl-llm-vocab-encode vocab (gethash "text" case)) nil)))
      (unless (equal actual (gethash "ids" case))
        (error "GPT-2 BPE mismatch (%s): expected %S got %S"
               (gethash "source" case) (gethash "ids" case) actual)))
    (setq count (1+ count)))
  (princ (format "GPT-2 BPE parity: %d hand and seeded cases\n" count)))
;;; convert-bpe-encode-test.el ends here
