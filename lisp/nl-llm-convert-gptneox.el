;;; nl-llm-convert-gptneox.el --- GPTNeoX conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--gptneox-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error
                (list (concat "KeyError: " (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-gptneox-gguf-operations (hparams block-count)
  "Return GPTNeoXModel.set_gguf_parameters operations from b13726."
  (let* ((context (nl-llm-convert--gptneox-required
                   hparams "max_position_embeddings"))
         (embedding (nl-llm-convert--gptneox-required hparams "hidden_size"))
         (feed-forward (nl-llm-convert--gptneox-required
                        hparams "intermediate_size"))
         (rotary-percent (nl-llm-convert--gptneox-required hparams "rotary_pct"))
         (heads (nl-llm-convert--gptneox-required
                 hparams "num_attention_heads"))
         (norm-epsilon (nl-llm-convert--gptneox-required
                        hparams "layer_norm_eps"))
         (parallel (gethash "use_parallel_residual" hparams t))
         (hidden-act (gethash "hidden_act" hparams))
         (rotary-width (if (zerop heads)
                           (signal 'error
                                   (list "ZeroDivisionError: integer division or modulo by zero"))
                         (truncate (* rotary-percent (floor embedding heads))))))
    (append (list (list 'add_context_length context)
                  (list 'add_embedding_length embedding)
                  (list 'add_block_count block-count)
                  (list 'add_feed_forward_length feed-forward)
                  (list 'add_rope_dimension_count rotary-width)
                  (list 'add_head_count heads)
                  (list 'add_parallel_residual parallel)
                  (list 'add_layer_norm_eps norm-epsilon))
            (when (nl-llm-convert--python-truthy-p hidden-act)
              (list (list 'add_hidden_act hidden-act))))))

(defun nl-llm-convert-gptneox-modify-step (name data hparams &optional tensor-map)
  "Apply GPTNeoXModel.modify_tensors to flat DATA from b13726.
DATA is returned in row-major order with the Q, K and V sections grouped
after the source's head-wise reshape and concatenation."
  (let* ((raw-head (gethash "n_head" hparams
                             (gethash "num_attention_heads" hparams)))
         (raw-embed (gethash "hidden_size" hparams
                              (gethash "n_embed" hparams)))
         (n-head (unless (eq raw-head :null) raw-head))
         (n-embed (unless (eq raw-embed :null) raw-embed))
         (weight (string-match-p
                  "\\`gpt_neox\\.layers\\.[0-9]+\\.attention\\.query_key_value\\.weight"
                  name))
         (bias (string-match-p
                "\\`gpt_neox\\.layers\\.[0-9]+\\.attention\\.query_key_value\\.bias"
                name)))
    (unless n-head (error "AssertionError: "))
    (unless n-embed (error "AssertionError: "))
    (when (or weight bias)
      (when (zerop n-head)
        (error "ZeroDivisionError: integer division or modulo by zero")))
    (let* ((head-width (if (or weight bias) (/ n-embed n-head) 0))
           (expected-count (cond (weight (* n-head 3 head-width n-embed))
                                 (bias (* n-head 3 head-width))
                                 (t nil)))
           (mapped (if tensor-map
                       (nl-llm-convert-map-tensor-name tensor-map name)
                     name)))
      (when (and expected-count (/= (length data) expected-count))
        (if weight
            (error "RuntimeError: shape '[%d, 3, %d, %d]' is invalid for input of size %d"
                   n-head head-width n-embed (length data))
          (error "RuntimeError: shape '[%d, 3, %d]' is invalid for input of size %d"
                 n-head head-width (length data))))
      (when expected-count
        (let (result)
          (dotimes (qkv 3)
            (dotimes (head n-head)
              (dotimes (inner head-width)
                (if weight
                    (dotimes (column n-embed)
                      (let ((index (+ (* (+ (* head 3) qkv) head-width n-embed)
                                      (* inner n-embed) column)))
                        (push (nth index data) result)))
                  (let ((index (+ (* (+ (* head 3) qkv) head-width) inner)))
                    (push (nth index data) result))))))
          (setq data (nreverse result))))
      (list :outputs (list (cons mapped data))))))

(provide 'nl-llm-convert-gptneox)

;;; nl-llm-convert-gptneox.el ends here
