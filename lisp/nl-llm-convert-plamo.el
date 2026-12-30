;;; nl-llm-convert-plamo.el --- Plamo conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--plamo-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-plamo-gguf-operations (hparams block-count file-type)
  "Return PlamoModel.set_gguf_parameters calls from b13726."
  (let* ((embedding (nl-llm-convert--plamo-required hparams "hidden_size"))
         (feed-forward
          (nl-llm-convert--plamo-required hparams "intermediate_size"))
         (heads (nl-llm-convert--plamo-required hparams "num_attention_heads"))
         (norm-epsilon (nl-llm-convert--plamo-required hparams "rms_norm_eps")))
    (list (list 'add_context_length 4096)
          (list 'add_embedding_length embedding)
          (list 'add_feed_forward_length feed-forward)
          (list 'add_block_count block-count)
          (list 'add_head_count heads)
          (list 'add_head_count_kv 5)
          (list 'add_layer_norm_rms_eps norm-epsilon)
          (list 'add_file_type file-type))))

(provide 'nl-llm-convert-plamo)

;;; nl-llm-convert-plamo.el ends here
