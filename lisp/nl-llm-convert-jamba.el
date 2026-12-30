;;; nl-llm-convert-jamba.el --- Jamba conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--jamba-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error
                (list (concat "KeyError: "
                              (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert--jamba-or (value default)
  "Return DEFAULT when VALUE has Python false truthiness."
  (if (nl-llm-convert--python-truthy-p value) value default))

(defun nl-llm-convert--jamba-find-hparam (hparams keys &optional optional)
  "Return first present key in KEYS, preserving b13726's KeyError."
  (let* ((missing (make-symbol "missing")) (all-keys keys) (value missing))
    (while (and keys (eq value missing))
      (setq value (gethash (car keys) hparams missing)
            keys (cdr keys)))
    (if (eq value missing)
        (if optional nil
          (signal 'error
                  (list (concat "KeyError: "
                                (nl-llm-convert--python-repr
                                 (concat "could not find any of: ["
                                         (mapconcat
                                          (lambda (key) (concat "'" key "'"))
                                          all-keys ", ") "]"))))))
      value)))

(defun nl-llm-convert-jamba-gguf-operations (hparams block-count file-type)
  "Return JambaModel.set_gguf_parameters calls from b13726."
  (let* ((d-model (nl-llm-convert--jamba-find-hparam
                   hparams '("hidden_size" "mamba_d_model")))
         (d-conv (nl-llm-convert--jamba-or
                  (nl-llm-convert--jamba-find-hparam hparams '("mamba_d_conv") t) 4))
         (d-inner (* (nl-llm-convert--jamba-required hparams "mamba_expand")
                     d-model))
         (d-state (nl-llm-convert--jamba-or
                   (nl-llm-convert--jamba-find-hparam hparams '("mamba_d_state") t) 16))
         (dt-rank (nl-llm-convert--jamba-or
                   (nl-llm-convert--jamba-find-hparam hparams '("mamba_dt_rank") t)
                   (- (floor d-model -16))))
         (epsilon (nl-llm-convert--jamba-or
                   (nl-llm-convert--jamba-find-hparam
                    hparams '("layer_norm_epsilon" "rms_norm_eps") t)
                   1e-6))
         (n-kv-head (nl-llm-convert--jamba-required
                     hparams "num_key_value_heads"))
         (attn-offset (nl-llm-convert--jamba-required hparams "attn_layer_offset"))
         (attn-period (nl-llm-convert--jamba-required hparams "attn_layer_period"))
         (n-kv-vec (append
                    (make-list (max 0 attn-offset) 0)
                    (let ((i attn-offset) (values nil))
                      (while (< i block-count)
                        (when (zerop attn-period)
                          (signal 'error
                                  (list "ZeroDivisionError: integer modulo by zero")))
                        (push (if (zerop (% (- i attn-offset) attn-period))
                                  n-kv-head 0)
                              values)
                        (setq i (1+ i)))
                      (nreverse values))))
         (context (nl-llm-convert--jamba-find-hparam
                   hparams '("max_position_embeddings" "n_ctx")))
         (intermediate (nl-llm-convert--jamba-required hparams "intermediate_size"))
         (heads (nl-llm-convert--jamba-required hparams "num_attention_heads"))
         (expert-count (nl-llm-convert--jamba-find-hparam
                        hparams '("num_local_experts" "num_experts")))
         (experts-per-token (nl-llm-convert--jamba-find-hparam
                             hparams '("num_experts_per_tok"
                                       "num_experts_per_token"))))
    (list (list 'add_block_count block-count)
          (list 'add_context_length context)
          (list 'add_embedding_length d-model)
          (list 'add_feed_forward_length intermediate)
          (list 'add_head_count heads)
          (list 'add_head_count_kv n-kv-vec)
          (list 'add_ssm_conv_kernel d-conv)
          (list 'add_ssm_inner_size d-inner)
          (list 'add_ssm_state_size d-state)
          (list 'add_ssm_time_step_rank dt-rank)
          (list 'add_layer_norm_rms_eps epsilon)
          (list 'add_expert_count expert-count)
          (list 'add_expert_used_count experts-per-token)
          (list 'add_file_type file-type))))

(defun nl-llm-convert-jamba-vocab-operations (tokenizer-model-present)
  "Return JambaModel.set_vocab calls for TOKENIZER-MODEL-PRESENT."
  (if (nl-llm-convert--python-truthy-p tokenizer-model-present)
      (list (list 'set_vocab_sentencepiece))
    (list (list 'set_vocab_llama_hf)
          (list 'add_add_space_prefix :false))))

(defun nl-llm-convert-jamba-prepare-expert-state (experts)
  "Apply JambaModel.prepare_tensors' pending-expert check to EXPERTS.
EXPERTS is nil, :null, or an ordered list of alists representing per-layer
expert dictionaries. Return nil if empty; otherwise signal the source error."
  (unless (or (null experts) (eq experts :null))
    (let (names)
      (dolist (bucket experts)
        (cond ((hash-table-p bucket)
               (maphash (lambda (name _data) (push name names)) bucket))
              ((listp bucket)
               (dolist (entry bucket) (push (car entry) names)))
              (t (signal 'error (list "TypeError: 'NoneType' object is not iterable")))))
      (setq names (nreverse names))
      (when names
        (signal 'error
                (list (concat "ValueError: Unprocessed experts: ["
                              (mapconcat #'nl-llm-convert--python-repr names ", ")
                              "]")))))))

(provide 'nl-llm-convert-jamba)

;;; nl-llm-convert-jamba.el ends here
