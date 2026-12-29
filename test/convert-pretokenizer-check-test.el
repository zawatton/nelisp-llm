;;; convert-pretokenizer-check-test.el --- BPE check text parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-gguf)
(require 'nl-llm-vocab)
(require 'nl-llm-convert-vocab)

(let* ((file (getenv "CONVERT_PRETOKENIZER_CHECK_CASE"))
       (case (with-temp-buffer
               (insert-file-contents file)
               (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (model (gethash "model" case))
       (gguf (nl-llm-gguf-open model))
       (vocab (nl-llm-vocab-from-gguf-metadata
               (lambda (key) (nl-llm-gguf-get gguf key))))
       (hash (nl-llm-convert-vocab-base-pre-hash vocab))
       (pre (nl-llm-convert-vocab-base-pre vocab)))
  (unless (and (equal hash (gethash "hash" case))
               (equal pre (gethash "expected" case)))
    (error "BPE check text mismatch hash=%s pre=%s expected=%s"
           hash pre (gethash "expected" case)))
  (princ (format "BPE check text parity: %d IDs, %s -> %s\n"
                 (gethash "id_count" case) hash pre)))
;;; convert-pretokenizer-check-test.el ends here
