;;; nl-llm-convert-aion.el --- Aion conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-aion-vocab-operations ()
  "Return the exact `AionModel.set_vocab' call sequence from b13726."
  '((set_vocab_gpt2)))

(provide 'nl-llm-convert-aion)
;;; nl-llm-convert-aion.el ends here
