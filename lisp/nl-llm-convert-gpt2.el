;;; nl-llm-convert-gpt2.el --- GPT-2 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--gpt2-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-gpt2-gguf-operations (hparams block-count file-type)
  "Return GPT2Model.set_gguf_parameters calls from b13726."
  (let* ((context (nl-llm-convert--gpt2-required hparams "n_ctx"))
         (embedding (nl-llm-convert--gpt2-required hparams "n_embd"))
         (feed-forward (* 4 embedding))
         (heads (nl-llm-convert--gpt2-required hparams "n_head"))
         (epsilon (nl-llm-convert--gpt2-required hparams "layer_norm_epsilon")))
    (list (list 'add_block_count block-count)
          (list 'add_context_length context)
          (list 'add_embedding_length embedding)
          (list 'add_feed_forward_length feed-forward)
          (list 'add_head_count heads)
          (list 'add_layer_norm_eps epsilon)
          (list 'add_file_type file-type))))

(provide 'nl-llm-convert-gpt2)

;;; nl-llm-convert-gpt2.el ends here
