;;; nl-llm-convert-flint.el --- Flint conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--flint-required-hparam (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error
                (list (concat "KeyError: " (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-flint-gguf-operations
    (parent-operations hparams block-count)
  "Append FlintModel.set_gguf_parameters calls after its parent."
  (let* ((dense (nl-llm-convert--flint-required-hparam hparams "mlp_only_layers"))
         (expected (number-sequence 0 (1- (length dense)))))
    (unless (equal dense expected)
      (error "ValueError: Flint dense layers must precede the MoE layers"))
    (let* ((shared (nl-llm-convert--flint-required-hparam
                    hparams "shared_expert_intermediate_size"))
           (moe (nl-llm-convert--flint-required-hparam
                 hparams "moe_intermediate_size"))
           (ratio (if (zerop moe)
                      (signal 'error
                              (list "ZeroDivisionError: integer division or modulo by zero"))
                    (floor shared moe)))
           (norm (nl-llm-convert--flint-required-hparam hparams "norm_topk_prob"))
           (sliding-window (nl-llm-convert--flint-required-hparam hparams "sliding_window"))
           (layer-types (nl-llm-convert--flint-required-hparam hparams "layer_types"))
           (no-rope (nl-llm-convert--flint-required-hparam hparams "no_rope_layer_indices"))
           (sliding-pattern
            (mapcar (lambda (kind) (if (equal kind "sliding_attention") t :false))
                    layer-types))
           (rope-pattern
            (mapcar (lambda (bid) (if (member bid no-rope) :false t))
                    (number-sequence 0 (1- block-count)))))
      (append parent-operations
              (list (list 'add_leading_dense_block_count (length dense))
                    (list 'add_expert_shared_count ratio)
                    (list 'add_expert_weights_norm norm)
                    (list 'add_expert_weights_scale 1.0)
                    (list 'add_sliding_window sliding-window)
                    (list 'add_sliding_window_pattern sliding-pattern)
                    (list 'add_rope_pattern rope-pattern))))))

(provide 'nl-llm-convert-flint)

;;; nl-llm-convert-flint.el ends here
