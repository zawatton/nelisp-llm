;;; nl-llm-convert-gptneox.el --- GPTNeoX conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--gptneox-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error
                (list (concat "KeyError: " (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-gptneox-gguf-operations (hparams block-count)
  "Return GPTNeoXModel.set_gguf_parameters operations from b13726."
  (let* ((context (nl-llm-convert--gptneox-required
                   hparams "max_position_embeddings"))
         (embedding (nl-llm-convert--gptneox-required hparams "hidden_size"))
         (feed-forward (nl-llm-convert--gptneox-required
                        hparams "intermediate_size"))
         (rotary-percent (nl-llm-convert--gptneox-required hparams "rotary_pct"))
         (heads (nl-llm-convert--gptneox-required
                 hparams "num_attention_heads"))
         (norm-epsilon (nl-llm-convert--gptneox-required
                        hparams "layer_norm_eps"))
         (parallel (gethash "use_parallel_residual" hparams t))
         (hidden-act (gethash "hidden_act" hparams))
         (rotary-width (if (zerop heads)
                           (signal 'error
                                   (list "ZeroDivisionError: integer division or modulo by zero"))
                         (truncate (* rotary-percent (floor embedding heads))))))
    (append (list (list 'add_context_length context)
                  (list 'add_embedding_length embedding)
                  (list 'add_block_count block-count)
                  (list 'add_feed_forward_length feed-forward)
                  (list 'add_rope_dimension_count rotary-width)
                  (list 'add_head_count heads)
                  (list 'add_parallel_residual parallel)
                  (list 'add_layer_norm_eps norm-epsilon))
            (when (nl-llm-convert--python-truthy-p hidden-act)
              (list (list 'add_hidden_act hidden-act))))))

(provide 'nl-llm-convert-gptneox)

;;; nl-llm-convert-gptneox.el ends here
