;;; nl-llm-convert-falcon.el --- Falcon conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--falcon-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-falcon-kv-head-count (hparams)
  "Return FalconModel.get_n_head_kv from b13726."
  (if (and (nl-llm-convert--python-truthy-p (gethash "multi_query" hparams))
           (not (nl-llm-convert--python-truthy-p
                 (gethash "new_decoder_architecture" hparams))))
      1
    (let* ((missing (make-symbol "missing"))
           (value (gethash "num_kv_heads" hparams missing)))
      (when (eq value missing)
        (setq value (gethash "n_head_kv" hparams missing)))
      (if (or (eq value missing) (not (nl-llm-convert--python-truthy-p value)))
          1
        value))))

(defun nl-llm-convert-falcon-gguf-operations (hparams rope-parameters block-count file-type)
  "Return FalconModel.set_gguf_parameters calls from b13726."
  (let* ((missing (make-symbol "missing"))
         (heads (gethash "num_attention_heads" hparams missing))
         (heads (if (or (eq heads missing) (eq heads :null))
                    (nl-llm-convert--falcon-required hparams "n_head")
                  heads))
         (kv-heads (nl-llm-convert-falcon-kv-head-count hparams))
         (embedding (nl-llm-convert--falcon-required hparams "hidden_size"))
         (epsilon (nl-llm-convert--falcon-required hparams "layer_norm_epsilon"))
         (rope-theta (gethash "rope_theta" rope-parameters)))
    (append
     (list (list 'add_context_length 2048)
           (list 'add_tensor_data_layout "jploski")
           (list 'add_embedding_length embedding)
           (list 'add_feed_forward_length (* 4 embedding))
           (list 'add_block_count block-count)
           (list 'add_head_count heads)
           (list 'add_head_count_kv kv-heads)
           (list 'add_layer_norm_eps epsilon)
           (list 'add_file_type file-type))
     (unless (or (null rope-theta) (eq rope-theta :null))
       (list (list 'add_rope_freq_base rope-theta))))))

(provide 'nl-llm-convert-falcon)

;;; nl-llm-convert-falcon.el ends here
