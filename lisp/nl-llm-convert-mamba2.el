;;; nl-llm-convert-mamba2.el --- Mamba2 conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--mamba2-find-hparam (hparams keys &optional optional)
  "Return first present Hparam in KEYS using b13726 `find_hparam' errors."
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

(defun nl-llm-convert--mamba2-or (value default)
  "Return DEFAULT when VALUE has Python false truthiness."
  (if (nl-llm-convert--python-truthy-p value) value default))

(defun nl-llm-convert-mamba2-gguf-operations
    (hparams model-arch d-model d-inner expand n-group block-count file-type)
  "Return Mamba2Model.set_gguf_parameters calls from b13726."
  (let* ((d-conv (nl-llm-convert--mamba2-or
                  (nl-llm-convert--mamba2-find-hparam
                   hparams '("conv_kernel" "d_conv") t) 4))
         (d-state (nl-llm-convert--mamba2-or
                   (nl-llm-convert--mamba2-find-hparam
                    hparams '("state_size" "d_state") t) 128))
         (head-dim (nl-llm-convert--mamba2-or
                    (nl-llm-convert--mamba2-find-hparam
                     hparams '("mamba_d_head" "head_dim") t) 64))
         (epsilon (nl-llm-convert--mamba2-or
                   (nl-llm-convert--mamba2-find-hparam
                    hparams '("layer_norm_epsilon" "rms_norm_eps") t) 1e-5)))
    (unless (equal model-arch "FALCON_H1")
      (unless (and (numberp d-inner) (numberp expand) (numberp d-model)
                   (= d-inner (* expand d-model)))
        (signal 'error (list "AssertionError: ")))
      (unless (and (numberp d-inner) (numberp head-dim)
                   (= (mod d-inner head-dim) 0))
        (signal 'error (list "AssertionError: "))))
    (list (list 'add_context_length 1048576)
          (list 'add_embedding_length d-model)
          (list 'add_feed_forward_length 0)
          (list 'add_head_count 0)
          (list 'add_block_count block-count)
          (list 'add_ssm_conv_kernel d-conv)
          (list 'add_ssm_inner_size d-inner)
          (list 'add_ssm_state_size d-state)
          (list 'add_ssm_time_step_rank (floor d-inner head-dim))
          (list 'add_ssm_group_count n-group)
          (list 'add_layer_norm_rms_eps epsilon)
          (list 'add_file_type file-type))))

(provide 'nl-llm-convert-mamba2)

;;; nl-llm-convert-mamba2.el ends here
