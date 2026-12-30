;;; nl-llm-convert-bloom.el --- Bloom conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-bloom-gguf-operations (hparams block-count file-type)
  "Return BloomModel.set_gguf_parameters calls from b13726."
  (let* ((missing (make-symbol "missing"))
         (hidden (gethash "hidden_size" hparams missing))
         (embedding (if (eq hidden missing)
                        (gethash "n_embed" hparams)
                      hidden))
         (legacy-head (gethash "n_head" hparams missing))
         (heads (if (eq legacy-head missing)
                    (gethash "num_attention_heads" hparams)
                  legacy-head)))
    (when (or (null heads) (eq heads :null))
      (signal 'error (list "AssertionError: ")))
    (when (or (null embedding) (eq embedding :null))
      (signal 'error (list "AssertionError: ")))
    (let ((context (gethash "seq_length" hparams missing)))
      (when (eq context missing) (setq context embedding))
      (list (list 'add_context_length context)
            (list 'add_embedding_length embedding)
            (list 'add_feed_forward_length (* 4 embedding))
            (list 'add_block_count block-count)
            (list 'add_head_count heads)
            (list 'add_head_count_kv heads)
            (list 'add_layer_norm_eps
                  (nl-llm-convert--bloom-required hparams "layer_norm_epsilon"))
            (list 'add_file_type file-type)))))

(defun nl-llm-convert--bloom-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(provide 'nl-llm-convert-bloom)

;;; nl-llm-convert-bloom.el ends here
