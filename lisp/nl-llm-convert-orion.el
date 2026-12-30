;;; nl-llm-convert-orion.el --- Orion conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-orion-gguf-operations (hparams block-count file-type)
  "Return OrionModel.set_gguf_parameters operations from b13726."
  (let* ((missing (make-symbol "missing"))
         (head-count (gethash "num_attention_heads" hparams missing))
         (head-count-kv (gethash "num_key_value_heads" hparams head-count))
         (context-length
          (catch 'found
            (dolist (key '("max_sequence_length" "max_position_embeddings"
                           "model_max_length"))
              (let ((value (gethash key hparams missing)))
                (unless (eq value missing) (throw 'found value))))
            missing)))
    (when (eq head-count missing)
      (signal 'error (list "KeyError: 'num_attention_heads'")))
    (when (eq context-length missing)
      (error "ValueError: gguf: can not find ctx length parameter."))
    (let ((embedding-length (gethash "hidden_size" hparams missing))
          (feed-forward-length (gethash "intermediate_size" hparams missing))
          (norm-epsilon (gethash "rms_norm_eps" hparams missing)))
      (when (eq embedding-length missing)
        (signal 'error (list "KeyError: 'hidden_size'")))
      (when (eq feed-forward-length missing)
        (signal 'error (list "KeyError: 'intermediate_size'")))
      (when (eq norm-epsilon missing)
        (signal 'error (list "KeyError: 'rms_norm_eps'")))
      (list (list 'add_file_type file-type)
            (list 'add_tensor_data_layout "Meta AI original pth")
            (list 'add_context_length context-length)
            (list 'add_embedding_length embedding-length)
            (list 'add_block_count block-count)
            (list 'add_feed_forward_length feed-forward-length)
            (list 'add_head_count head-count)
            (list 'add_head_count_kv head-count-kv)
            (list 'add_layer_norm_eps norm-epsilon)))))

(provide 'nl-llm-convert-orion)

;;; nl-llm-convert-orion.el ends here
