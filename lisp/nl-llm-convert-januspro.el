;;; nl-llm-convert-januspro.el --- Janus-Pro conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)
(require 'cl-lib)

(defun nl-llm-convert-januspro-vision-gguf-operations
    (file-type vision-hparams n-embd-text n-block-keys preprocessor-config)
  "Return JanusProVisionModel.set_gguf_parameters calls from b13726."
  (append
   (nl-llm-convert-mmproj-gguf-operations
    file-type t nil vision-hparams nil n-embd-text n-block-keys nil
    preprocessor-config nil nil)
   (let ((layer-norm-eps (gethash "layer_norm_eps" vision-hparams 1e-6))
         (hidden-act (gethash "hidden_act" vision-hparams "")))
     (append
      (list (list 'add_clip_projector_type "janus_pro")
            (list 'add_vision_attention_layernorm_eps layer-norm-eps))
      (let ((activation (downcase
                         (if (eq hidden-act :null) "None"
                           (if (eq hidden-act :false) "False"
                             (nl-llm-convert--python-str hidden-act))))))
        (cond ((equal activation "gelu")
               (list (list 'add_vision_use_gelu t)))
              ((equal activation "silu")
               (list (list 'add_vision_use_silu t)))
              (t nil)))))))

(defun nl-llm-convert-januspro-text-filter-tensor (item)
  "Apply JanusProModel.filter_tensors to (NAME . GENERATOR) ITEM."
  (let* ((name (car item))
         (generator (cdr item))
         (skip-prefixes '("model.vision_model." "model.aligner."
                          "model.vqmodel." "model.generation_embeddings."
                          "model.generation_aligner." "model.generation_head.")))
    (unless (cl-some (lambda (prefix) (string-prefix-p prefix name))
                     skip-prefixes)
      (cons (nl-llm-convert-modelbase-filter-tensor-name name) generator))))

(defun nl-llm-convert-januspro-vision-initialize-hparams (hparams)
  "Apply JanusProVisionModel.__init__'s intermediate-size fallback to HPARAMS."
  (unless (hash-table-p hparams)
    (signal 'error (list "AssertionError: ")))
  (let ((missing (make-symbol "missing")))
    (when (eq (gethash "intermediate_size" hparams missing) missing)
      (let ((mlp-ratio (gethash "mlp_ratio" hparams missing))
            (hidden-size (gethash "hidden_size" hparams missing)))
        (unless (or (eq mlp-ratio missing) (eq mlp-ratio :null)
                    (eq hidden-size missing) (eq hidden-size :null))
          (puthash "intermediate_size"
                   (nl-llm-convert--round-to-even (* hidden-size mlp-ratio))
                   hparams))))
    hparams))

(provide 'nl-llm-convert-januspro)

;;; nl-llm-convert-januspro.el ends here
