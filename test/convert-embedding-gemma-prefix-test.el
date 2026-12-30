;;; convert-embedding-gemma-prefix-test.el --- EmbeddingGemma prefix parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_EMBEDDING_GEMMA_PREFIX_CASES")
                 "/tmp/convert-embedding-gemma-prefix-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let ((actual (nl-llm-convert-embedding-gemma-dense-prefix
                   (gethash "path" case))))
      (unless (equal actual (gethash "expected" case))
        (error "EmbeddingGemma prefix case %s: expected %S, got %S"
               count (gethash "expected" case) actual)))
    (setq count (1+ count)))
  (princ (format "EmbeddingGemma dense-prefix parity: %d cases passed\n" count)))

;;; convert-embedding-gemma-prefix-test.el ends here
