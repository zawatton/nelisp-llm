;;; nl-llm-convert-minicpm3.el --- MiniCPM3 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--minicpm3-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-minicpm3-gguf-operations (hparams block-count file-type)
  "Return MiniCPM3Model.set_gguf_parameters calls from b13726."
  (let* ((context (nl-llm-convert--minicpm3-required
                   hparams "max_position_embeddings"))
         (embedding (nl-llm-convert--minicpm3-required hparams "hidden_size"))
         (feed-forward (nl-llm-convert--minicpm3-required
                        hparams "intermediate_size"))
         (heads (nl-llm-convert--minicpm3-required
                 hparams "num_attention_heads"))
         (kv-heads (nl-llm-convert--minicpm3-required
                    hparams "num_key_value_heads"))
         (norm-epsilon (nl-llm-convert--minicpm3-required hparams "rms_norm_eps"))
         (vocab-size (nl-llm-convert--minicpm3-required hparams "vocab_size"))
         (missing (make-symbol "missing"))
         (q-lora (gethash "q_lora_rank" hparams missing))
         (kv-lora (nl-llm-convert--minicpm3-required hparams "kv_lora_rank"))
         (nope-dim (nl-llm-convert--minicpm3-required hparams "qk_nope_head_dim"))
         (rope-dim (nl-llm-convert--minicpm3-required hparams "qk_rope_head_dim")))
    (append
     (list (list 'add_file_type file-type)
           (list 'add_context_length context)
           (list 'add_embedding_length embedding)
           (list 'add_block_count block-count)
           (list 'add_feed_forward_length feed-forward)
           (list 'add_head_count heads)
           (list 'add_head_count_kv kv-heads)
           (list 'add_layer_norm_rms_eps norm-epsilon)
           (list 'add_vocab_size vocab-size))
     (unless (or (eq q-lora missing) (eq q-lora :null))
       (list (list 'add_q_lora_rank q-lora)))
     (list (list 'add_kv_lora_rank kv-lora)
           (list 'add_key_length (+ nope-dim rope-dim))
           (list 'add_rope_dimension_count rope-dim)))))

(provide 'nl-llm-convert-minicpm3)

;;; nl-llm-convert-minicpm3.el ends here
