;;; nl-llm-convert-arwkv7.el --- ARWkv7 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--arwkv7-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-arwkv7-gguf-operations (hparams block-count file-type)
  "Return ARwkv7Model.set_gguf_parameters calls from b13726."
  (let* ((hidden (nl-llm-convert--arwkv7-required hparams "hidden_size"))
         (head-size (nl-llm-convert--arwkv7-required hparams "head_size"))
         (norm-epsilon (nl-llm-convert--arwkv7-required hparams "rms_norm_eps"))
         (feed-forward
          (nl-llm-convert--arwkv7-required hparams "intermediate_size"))
         (has-gate (nl-llm-convert--arwkv7-required hparams "wkv_has_gate"))
         (version (nl-llm-convert--arwkv7-required hparams "wkv_version")))
    (unless (and (numberp version) (= version 7))
      (signal 'error (list "AssertionError: ")))
    (list (list 'add_context_length 1048576)
          (list 'add_embedding_length hidden)
          (list 'add_block_count block-count)
          (list 'add_layer_norm_rms_eps norm-epsilon)
          (list 'add_wkv_head_size head-size)
          (list 'add_decay_lora_rank 64)
          (list 'add_iclr_lora_rank 64)
          (list 'add_value_residual_mix_lora_rank 32)
          (list 'add_gate_lora_rank
                (if (nl-llm-convert--python-truthy-p has-gate) 128 0))
          (list 'add_feed_forward_length feed-forward)
          (list 'add_file_type file-type)
          (list 'add_token_shift_count 1)
          (list 'add_head_count 0))))

(provide 'nl-llm-convert-arwkv7)

;;; nl-llm-convert-arwkv7.el ends here
