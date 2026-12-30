;;; nl-llm-convert-mpt.el --- MPT conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--mpt-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-mpt-gguf-operations (hparams block-count)
  "Return MPTModel.set_gguf_parameters calls from b13726."
  (let* ((context (nl-llm-convert--mpt-required hparams "max_seq_len"))
         (embedding (nl-llm-convert--mpt-required hparams "d_model"))
         (heads (nl-llm-convert--mpt-required hparams "n_heads"))
         (attention (nl-llm-convert--mpt-required hparams "attn_config"))
         (kv-heads (gethash "kv_n_heads" attention))
         (clip (nl-llm-convert--mpt-required attention "clip_qkv"))
         (alibi (nl-llm-convert--mpt-required attention "alibi"))
         (bias (and (nl-llm-convert--python-truthy-p alibi)
                    (nl-llm-convert--mpt-required attention "alibi_bias_max"))))
    (append
     (list (list 'add_context_length context)
           (list 'add_embedding_length embedding)
           (list 'add_block_count block-count)
           (list 'add_feed_forward_length (* 4 embedding))
           (list 'add_head_count heads))
     (when (nl-llm-convert--python-truthy-p kv-heads)
       (list (list 'add_head_count_kv kv-heads)))
     (list (list 'add_layer_norm_eps 1e-5))
     (unless (eq clip :null)
       (list (list 'add_clamp_kqv clip)))
     (list (list 'add_max_alibi_bias
                 (if (nl-llm-convert--python-truthy-p alibi) bias 0.0))))))

(provide 'nl-llm-convert-mpt)

;;; nl-llm-convert-mpt.el ends here
