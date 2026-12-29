;;; convert-spm-writer-test.el --- SentencePiece GGUF writer parity -*- lexical-binding: t; -*-
(require 'json)
(require 'nl-llm-convert-spm)
(require 'nl-llm-gguf-write)

(let* ((file (getenv "CONVERT_SPM_WRITER_CASE"))
       (case (with-temp-buffer
               (insert-file-contents file)
               (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (output "/tmp/convert-spm-writer-actual.gguf")
       (fields (nl-llm-convert-spm-gguf-fields
                (gethash "model_dir" case) (gethash "vocab_size" case))))
  (nl-llm-gguf-write-new output fields)
  (let ((actual (with-temp-buffer
                  (set-buffer-multibyte nil)
                  (insert-file-contents-literally output)
                  (buffer-string)))
        (expected (with-temp-buffer
                    (set-buffer-multibyte nil)
                    (insert-file-contents-literally (gethash "reference" case))
                    (buffer-string)))
        (gguf (nl-llm-gguf-open output)))
    (unless (string= actual expected)
      (let ((i 0))
        (while (and (< i (length expected)) (= (aref expected i) (aref actual i)))
          (setq i (1+ i)))
        (error "SentencePiece GGUF differs at byte %d: expected %S got %S"
               i (substring expected i (min (length expected) (+ i 16)))
               (substring actual i (min (length actual) (+ i 16)))))
      )
    (unless (and (equal (nl-llm-gguf-get gguf "tokenizer.ggml.model") "llama")
                 (equal (nl-llm-gguf-get gguf "tokenizer.ggml.pre") "default")
                 (= (length (nl-llm-gguf-get gguf "tokenizer.ggml.tokens"))
                    (gethash "vocab_size" case)))
      (error "SentencePiece GGUF metadata failed readback")))
  (princ (format "SentencePiece GGUF byte parity: %d tokens\n"
                 (gethash "vocab_size" case))))
;;; convert-spm-writer-test.el ends here
