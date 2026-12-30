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

(defun nl-llm-convert-januspro-map-aligner-tensor (data name)
  "Apply JanusProVisionModel._map_aligner_tensor to DATA and NAME."
  (let* ((suffix (if (string-suffix-p ".bias" name) ".bias" ".weight"))
         (prefix (cond ((string-prefix-p "model.aligner." name) "model.aligner.")
                       ((string-prefix-p "aligner." name) "aligner.")))
         (local-name (if prefix (substring name (length prefix)) nil))
         (mm-index
          (cond ((and local-name (string-prefix-p "fc1." local-name)) 0)
                ((and local-name (string-prefix-p "hidden_layers." local-name))
                 (let* ((start (length "hidden_layers."))
                        (separator (string-match "\\." local-name start)))
                   (unless separator
                     (signal 'error
                             (list (concat "ValueError: Unexpected Janus aligner tensor name: "
                                           name))))
                   (let* ((text (substring local-name start separator))
                          (digits (nl-llm-convert--python-int-text text)))
                     (unless digits
                       (signal 'error
                               (list (concat "ValueError: invalid literal for int() with base 10: "
                                             (nl-llm-convert--python-repr text)))))
                     (1+ (string-to-number digits))))))))
    (unless prefix
      (signal 'error (list (concat "ValueError: Unsupported Janus aligner prefix: " name))))
    (unless mm-index
      (signal 'error (list (concat "ValueError: Unsupported Janus aligner tensor: " name))))
    (list (list (nl-llm-convert-format-model-tensor-name
                 "MMPROJ" "V_MMPROJ" mm-index suffix)
                data))))

(defun nl-llm-convert-januspro-vision-filter-tensor (item)
  "Apply JanusProVisionModel.filter_tensors to (NAME . GENERATOR) ITEM."
  (let* ((name (car item))
         (generator (cdr item))
         (skip-prefixes '("model.vqmodel." "vqmodel."
                          "model.generation_embeddings." "generation_embeddings."
                          "model.generation_aligner." "generation_aligner."
                          "model.generation_head." "generation_head.")))
    (unless (cl-some (lambda (prefix) (string-prefix-p prefix name))
                     skip-prefixes)
      (let ((filtered (nl-llm-convert-mmproj-filter-tensor-name name)))
        (when filtered (cons filtered generator))))))

(defun nl-llm-convert-januspro-vision-modify-tensors (data name bid tensor-map)
  "Apply JanusProVisionModel.modify_tensors to DATA, NAME, BID, and TENSOR-MAP."
  (ignore bid)
  (cond ((or (string-prefix-p "model.aligner." name)
             (string-prefix-p "aligner." name))
         (nl-llm-convert-januspro-map-aligner-tensor data name))
        ((or (string-prefix-p "model.vision_model." name)
             (string-prefix-p "vision_model." name))
         (list (nl-llm-convert-mmproj-modify-step data name tensor-map)))
        (t nil)))

(provide 'nl-llm-convert-januspro)

;;; nl-llm-convert-januspro.el ends here
