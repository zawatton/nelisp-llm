;;; nl-llm-convert-openelm.el --- OpenELM conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--openelm-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-openelm-gguf-operations
    (hparams block-count n-embedding kv-heads query-heads feed-forward file-type)
  "Return OpenELMModel.set_gguf_parameters calls from b13726."
  (let ((head-dim (nl-llm-convert--openelm-required hparams "head_dim")))
    (unless (= block-count (length kv-heads))
      (signal 'error (list "AssertionError: ")))
    (unless (= block-count (length query-heads))
      (signal 'error (list "AssertionError: ")))
    (unless (= block-count (length feed-forward))
      (signal 'error (list "AssertionError: ")))
    (list (list 'add_block_count block-count)
          (list 'add_context_length
                (nl-llm-convert--openelm-required hparams "max_context_length"))
          (list 'add_embedding_length n-embedding)
          (list 'add_feed_forward_length feed-forward)
          (list 'add_head_count query-heads)
          (list 'add_head_count_kv kv-heads)
          (list 'add_rope_freq_base
                (nl-llm-convert--openelm-required hparams "rope_freq_constant"))
          (list 'add_layer_norm_rms_eps 1e-6)
          (list 'add_rope_dimension_count (truncate head-dim))
          (list 'add_key_length head-dim)
          (list 'add_value_length head-dim)
          (list 'add_file_type file-type))))

(provide 'nl-llm-convert-openelm)

;;; nl-llm-convert-openelm.el ends here
