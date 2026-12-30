;;; nl-llm-convert-mamba.el --- Mamba conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--mamba-find-hparam (hparams keys &optional optional)
  "Return first present Hparam in KEYS or signal b13726's missing-key text."
  (let ((missing (make-symbol "missing")) (all-keys keys)
        (value nil) (found nil))
    (while (and keys (not found))
      (setq value (gethash (car keys) hparams missing)
            found (not (eq value missing))
            keys (cdr keys)))
    (if found value
      (if optional nil
        (signal 'error
                (list (concat "KeyError: \"could not find any of: ["
                              (mapconcat (lambda (key) (concat "'" key "'"))
                                         all-keys ", ") "]\"")))))))

(defun nl-llm-convert--mamba-or (value default)
  "Return DEFAULT when VALUE has Python false truthiness."
  (if (nl-llm-convert--python-truthy-p value) value default))

(defun nl-llm-convert-mamba-gguf-operations (hparams block-count file-type)
  "Return MambaModel.set_gguf_parameters calls from b13726."
  (let* ((d-model (nl-llm-convert--mamba-find-hparam
                   hparams '("hidden_size" "d_model")))
         (d-conv (nl-llm-convert--mamba-or
                  (nl-llm-convert--mamba-find-hparam
                   hparams '("conv_kernel" "d_conv") t) 4))
         (d-inner (nl-llm-convert--mamba-or
                   (nl-llm-convert--mamba-find-hparam
                    hparams '("intermediate_size" "d_inner") t)
                   (* 2 d-model)))
         (d-state (nl-llm-convert--mamba-or
                   (nl-llm-convert--mamba-find-hparam
                    hparams '("state_size" "d_state") t) 16))
         (dt-rank (nl-llm-convert--mamba-or
                   (nl-llm-convert--mamba-find-hparam
                    hparams '("time_step_rank" "dt_rank") t)
                   (- (floor d-model -16))))
         (epsilon (nl-llm-convert--mamba-or
                   (nl-llm-convert--mamba-find-hparam
                    hparams '("layer_norm_epsilon" "rms_norm_eps") t) 1e-5))
         (model-type (nl-llm-convert--mamba-find-hparam
                      hparams '("model_type") t)))
    (unless (and (numberp d-inner) (= d-inner (* 2 d-model)))
      (signal 'error (list "AssertionError: ")))
    (list (list 'add_context_length 1048576)
          (list 'add_embedding_length d-model)
          (list 'add_feed_forward_length 0)
          (list 'add_head_count 0)
          (list 'add_block_count block-count)
          (list 'add_ssm_conv_kernel d-conv)
          (list 'add_ssm_inner_size d-inner)
          (list 'add_ssm_state_size d-state)
          (list 'add_ssm_time_step_rank dt-rank)
          (list 'add_layer_norm_rms_eps epsilon)
          (list 'add_ssm_dt_b_c_rms
                (if (equal model-type "falcon_mamba") t :false))
          (list 'add_file_type file-type))))

(provide 'nl-llm-convert-mamba)

;;; nl-llm-convert-mamba.el ends here
