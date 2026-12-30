;;; nl-llm-convert-codeshell.el --- CodeShell conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-codeshell-gguf-operations (hparams block-count file-type)
  "Return CodeShellModel.set_gguf_parameters operations from b13726."
  (let ((missing (make-symbol "missing")))
    (cl-labels ((required (key)
                  (let ((value (gethash key hparams missing)))
                    (if (eq value missing)
                        (error "KeyError: %s" (nl-llm-convert--python-repr key))
                      value))))
      (list (list 'add_context_length (required "n_positions"))
            (list 'add_embedding_length (required "n_embd"))
            (list 'add_feed_forward_length (* 4 (required "n_embd")))
            (list 'add_block_count block-count)
            (list 'add_head_count (required "n_head"))
            (list 'add_head_count_kv (required "num_query_groups"))
            (list 'add_layer_norm_eps (required "layer_norm_epsilon"))
            (list 'add_file_type file-type)
            (list 'add_rope_freq_base 10000.0)
            (list 'add_rope_scaling_type "LINEAR")
            (list 'add_rope_scaling_factor 1.0)))))

(provide 'nl-llm-convert-codeshell)

;;; nl-llm-convert-codeshell.el ends here
