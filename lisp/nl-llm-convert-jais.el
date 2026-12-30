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

(defun nl-llm-convert-jais-init-state (hparams)
  "Apply JaisModel.__init__ hparam checks and scales to HPARAMS."
  (unless (equal (nl-llm-convert--jais-required hparams "activation_function")
                 "swiglu")
    (signal 'error (list "AssertionError: ")))
  (unless (equal (nl-llm-convert--jais-required hparams "position_embedding_type")
                 "alibi")
    (signal 'error (list "AssertionError: ")))
  (let* ((missing (make-symbol "missing"))
         (mup-embed (gethash "mup_embeddings_scale" hparams missing))
         (embed (gethash "embeddings_scale" hparams missing))
         (embeddings-scale
          (cond ((not (eq mup-embed missing)) mup-embed)
                ((not (eq embed missing)) embed)
                (t (signal 'error (list "AssertionError: ")))))
         (mup-alpha (gethash "mup_output_alpha" hparams missing))
         (width (gethash "width_scale" hparams missing))
         (mup-width (gethash "mup_width_scale" hparams missing))
         (width-scale
          (cond ((not (eq mup-alpha missing))
                 (if (eq mup-width missing)
                     (signal 'error (list "AssertionError: "))
                   (* mup-alpha mup-width)))
                ((not (eq width missing)) width)
                (t (signal 'error (list "AssertionError: "))))))
    (list :embeddings-scale embeddings-scale :width-scale width-scale
          :max-alibi-bias 8.0)))

(defun nl-llm-convert-jais-prepare-operations (max-alibi-bias)
  "Return JaisModel.prepare_tensors writer calls for MAX-ALIBI-BIAS."
  (list (list 'add_max_alibi_bias max-alibi-bias)))

(defun nl-llm-convert-jais-alibi-bias (head-count slopes)
  "Calculate Jais's maximum ALiBi bias from HEAD-COUNT and SLOPES."
  (unless (> head-count 0)
    (signal 'error (list "ValueError: math domain error")))
  (unless slopes
    (signal 'error (list "IndexError: list index out of range")))
  (let ((first-slope (car slopes)))
    (unless (> first-slope 0)
      (signal 'error (list "ValueError: math domain error")))
    (let* ((closest (expt 2 (floor (/ (log head-count) (log 2.0)))))
           (value (* (/ (log first-slope) (log 2.0)) closest))
           (lower (floor value))
           (fraction (- value lower))
           (rounded (cond ((< fraction 0.5) lower)
                          ((> fraction 0.5) (1+ lower))
                          ((zerop (% lower 2)) lower)
                          (t (1+ lower)))))
      (- rounded))))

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
