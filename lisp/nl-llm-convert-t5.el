;;; nl-llm-convert-t5.el --- T5 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--t5-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-t5-gguf-operations (hparams block-count file-type &optional encoder-only)
  "Return T5Model or T5EncoderModel parameter calls from b13726."
  (let* ((context (gethash "n_positions" hparams))
         (context (if (or (null context) (eq context :null)) 512 context))
         (embedding (nl-llm-convert--t5-required hparams "d_model"))
         (feed-forward (nl-llm-convert--t5-required hparams "d_ff"))
         (decoder-count (gethash "num_decoder_layers" hparams))
         (heads (nl-llm-convert--t5-required hparams "num_heads"))
         (head-width (nl-llm-convert--t5-required hparams "d_kv"))
         (epsilon (nl-llm-convert--t5-required hparams "layer_norm_epsilon"))
         (buckets (nl-llm-convert--t5-required
                   hparams "relative_attention_num_buckets"))
         (decoder-start (unless encoder-only
                          (nl-llm-convert--t5-required
                           hparams "decoder_start_token_id"))))
    (append
     (list (list 'add_context_length context)
           (list 'add_embedding_length embedding)
           (list 'add_feed_forward_length feed-forward)
           (list 'add_block_count block-count))
     (unless (or encoder-only (null decoder-count) (eq decoder-count :null))
       (list (list 'add_decoder_block_count decoder-count)))
     (list (list 'add_head_count heads)
           (list 'add_key_length head-width)
           (list 'add_value_length head-width)
           (list 'add_layer_norm_eps epsilon)
           (list 'add_relative_attn_buckets_count buckets)
           (list 'add_layer_norm_rms_eps epsilon))
     (unless encoder-only
       (list (list 'add_decoder_start_token_id decoder-start)))
     (list (list 'add_file_type file-type)))))

(provide 'nl-llm-convert-t5)

;;; nl-llm-convert-t5.el ends here
