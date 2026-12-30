;;; nl-llm-convert-phi2.el --- Phi-2 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--phi2-find-hparam (hparams keys)
  "Return the first present key in KEYS using b13726 `find_hparam' errors."
  (let ((missing (make-symbol "missing")) (all-keys keys)
        (value nil) (found nil))
    (while (and keys (not found))
      (setq value (gethash (car keys) hparams missing)
            found (not (eq value missing))
            keys (cdr keys)))
    (if found value
      (signal 'error
              (list (concat "KeyError: \"could not find any of: ["
                            (mapconcat (lambda (key)
                                         (concat "'" key "'"))
                                       all-keys ", ") "]\""))))))

(defun nl-llm-convert-phi2-gguf-operations (hparams rope-parameters block-count file-type)
  "Return Phi2Model.set_gguf_parameters calls from b13726."
  (let* ((missing (make-symbol "missing"))
         (rotary-factor (gethash "partial_rotary_factor" rope-parameters missing)))
    (when (eq rotary-factor missing)
      (signal 'error (list "KeyError: 'partial_rotary_factor'")))
    (let* ((embedding (nl-llm-convert--phi2-find-hparam
                       hparams '("hidden_size" "n_embd")))
           (heads (nl-llm-convert--phi2-find-hparam
                   hparams '("num_attention_heads" "n_head")))
           (context (nl-llm-convert--phi2-find-hparam
                     hparams '("n_positions" "max_position_embeddings")))
           (feed-forward (* 4 embedding))
           (epsilon (nl-llm-convert--phi2-find-hparam
                     hparams '("layer_norm_epsilon" "layer_norm_eps"))))
      (when (zerop heads)
        (signal 'error (list "ZeroDivisionError: integer division or modulo by zero")))
      (list (list 'add_context_length context)
            (list 'add_embedding_length embedding)
            (list 'add_feed_forward_length feed-forward)
            (list 'add_block_count block-count)
            (list 'add_head_count heads)
            (list 'add_head_count_kv heads)
            (list 'add_layer_norm_eps epsilon)
            (list 'add_rope_dimension_count
                  (floor (truncate (* rotary-factor embedding)) heads))
            (list 'add_file_type file-type)
            (list 'add_add_bos_token :false)))))

(provide 'nl-llm-convert-phi2)

;;; nl-llm-convert-phi2.el ends here
