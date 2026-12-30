;;; nl-llm-convert-jais.el --- Jais conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--jais-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-jais-filter-tensor-name (name)
  "Apply b13726 JaisModel.filter_tensors to NAME.

Drop attention bias buffers; normalize other names through ModelBase."
  (unless (string-suffix-p ".attn.bias" name)
    (nl-llm-convert-filter-base-tensor-name name)))

(defun nl-llm-convert-jais-vocab-operations ()
  "Return JaisModel.set_vocab calls from b13726."
  (list (list 'set_vocab_gpt2)))

(defun nl-llm-convert-jais-gguf-operations (hparams block-count file-type)
  "Return JaisModel.set_gguf_parameters calls from b13726."
  (let* ((context (nl-llm-convert--jais-required hparams "n_positions"))
         (embedding (nl-llm-convert--jais-required hparams "n_embd"))
         (feed-forward (nl-llm-convert--jais-required hparams "n_inner"))
         (heads (nl-llm-convert--jais-required hparams "n_head"))
         (epsilon (nl-llm-convert--jais-required hparams "layer_norm_epsilon")))
    (list (list 'add_block_count block-count)
          (list 'add_context_length context)
          (list 'add_embedding_length embedding)
          (list 'add_feed_forward_length feed-forward)
          (list 'add_head_count heads)
          (list 'add_layer_norm_eps epsilon)
          (list 'add_file_type file-type))))

(defun nl-llm-convert-jais2-gguf-operations (hparams block-count file-type)
  "Return Jais2Model.set_gguf_parameters calls from b13726."
  (let ((parent (nl-llm-convert-jais-gguf-operations
                 hparams block-count file-type)))
    (let* ((hidden (nl-llm-convert--jais-required hparams "hidden_size"))
           (heads (nl-llm-convert--jais-required hparams "num_attention_heads"))
           (default-head-dim
            (if (zerop heads)
                (signal 'error
                        (list "ZeroDivisionError: integer division or modulo by zero"))
              (floor hidden heads)))
           (head-dim (gethash "head_dim" hparams default-head-dim)))
      (append parent (list (list 'add_rope_dimension_count head-dim))))))

(provide 'nl-llm-convert-jais)

;;; nl-llm-convert-jais.el ends here
