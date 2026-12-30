;;; nl-llm-convert-stablelm.el --- StableLM conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--stablelm-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-stablelm-gguf-operations (hparams rope-parameters block-count file-type)
  "Return StableLMModel.set_gguf_parameters calls from b13726."
  (let* ((missing (make-symbol "missing"))
         (context (nl-llm-convert--stablelm-required hparams "max_position_embeddings"))
         (embedding (nl-llm-convert--stablelm-required hparams "hidden_size"))
         (feed-forward (nl-llm-convert--stablelm-required hparams "intermediate_size"))
         (rotary-factor (gethash "partial_rotary_factor" rope-parameters missing)))
    (when (eq rotary-factor missing)
      (signal 'error (list "KeyError: 'partial_rotary_factor'")))
    (let ((heads (nl-llm-convert--stablelm-required hparams "num_attention_heads")))
    (when (zerop heads)
      (signal 'error (list "ZeroDivisionError: integer division or modulo by zero")))
    (let* ((rotary-width (truncate (* rotary-factor (floor embedding heads))))
           (kv-heads (nl-llm-convert--stablelm-required hparams "num_key_value_heads"))
           (parallel (gethash "use_parallel_residual" hparams t))
           (norm-epsilon (let ((value (gethash "layer_norm_eps" hparams missing)))
                           (if (eq value missing)
                               (setq value (gethash "norm_eps" hparams missing)))
                           (if (eq value missing)
                               (signal 'error
                                       (list "KeyError: \"could not find any of: ['layer_norm_eps', 'norm_eps']\""))
                             value)))
           (rope-theta (gethash "rope_theta" rope-parameters missing)))
      (append
       (list (list 'add_context_length context)
             (list 'add_embedding_length embedding)
             (list 'add_block_count block-count)
             (list 'add_feed_forward_length feed-forward)
             (list 'add_rope_dimension_count rotary-width)
             (list 'add_head_count heads)
             (list 'add_head_count_kv kv-heads)
             (list 'add_parallel_residual parallel)
             (list 'add_layer_norm_eps norm-epsilon)
             (list 'add_file_type file-type))
       (unless (or (eq rope-theta missing) (eq rope-theta :null))
         (list (list 'add_rope_freq_base rope-theta))))))))

(provide 'nl-llm-convert-stablelm)

;;; nl-llm-convert-stablelm.el ends here
