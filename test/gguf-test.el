;;; gguf-test.el --- GGUF reader smoke tests -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)

(let* ((path "/tmp/llama-ref/src/models/ggml-vocab-bert-bge.gguf")
       (g (nl-llm-gguf-open path)))
  (unless (= (nl-llm-gguf-version g) 3) (error "reference GGUF version mismatch"))
  (unless (= (length (nl-llm-gguf-keys g)) 20) (error "reference GGUF key count mismatch"))
  (unless (equal (nl-llm-gguf-get g "tokenizer.ggml.model") "bert")
    (error "reference GGUF string metadata mismatch"))
  (unless (= (length (nl-llm-gguf-get g "tokenizer.ggml.tokens")) 30522)
    (error "reference GGUF lazy string array mismatch")))

(princ "GGUF reader smoke tests passed\n")
;;; gguf-test.el ends here
