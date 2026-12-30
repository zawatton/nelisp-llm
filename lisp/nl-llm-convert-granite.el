;;; nl-llm-convert-granite.el --- Granite conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-granite-filter-tensor-name (name)
  "Apply GraniteModel.filter_tensors and its b13726 parent name rules.
Return nil for discarded multimodal tensors, otherwise the normalized name."
  (if (or (string-prefix-p "encoder." name)
          (string-match-p "image_" name)
          (string-match-p "layerwise_projectors" name)
          (string-match-p "spatial_projectors" name))
      nil
    (setq name (replace-regexp-in-string "text_model\\." "" name t t))
    (when (string-suffix-p "e_score_correction_bias" name)
      (setq name
            (replace-regexp-in-string "e_score_correction_bias"
                                      "e_score_correction.bias" name t t)))
    (replace-regexp-in-string "language_model\\." "" name t t)))

(defun nl-llm-convert-granite-swa-filter-tensor-name (name)
  "Apply GraniteSWAModel.filter_tensors from b13726 to NAME."
  (nl-llm-convert-granite-filter-tensor-name
   (if (string-suffix-p "sinks" name) (concat name ".weight") name)))

(defun nl-llm-convert-granite4-normalized-projector-map (global-config)
  "Apply Granite4VisionMmprojModel.get_normalized_projector_map from b13726."
  (let* ((text-config (gethash "text_config" global-config))
         (vision-config (gethash "vision_config" global-config))
         (text-layers (gethash "num_hidden_layers" text-config))
         (vision-layers (gethash "num_hidden_layers" vision-config))
         (deepstack (gethash "deepstack_layer_map" global-config))
         (spatial (gethash "spatial_target_layers" global-config))
         (spatial-vision (gethash "spatial_vision_layer" global-config -1))
         (result nil))
    (unless text-config
      (error "KeyError: 'text_config'"))
    (unless vision-config
      (error "KeyError: 'vision_config'"))
    (unless text-layers
      (error "KeyError: 'num_hidden_layers'"))
    (unless vision-layers
      (error "KeyError: 'num_hidden_layers'"))
    (when (eq deepstack :null) (setq deepstack nil))
    (when (eq spatial :null) (setq spatial nil))
    (dolist
        (pair (sort (copy-tree deepstack)
                    (lambda (a b)
                      (if (= (car a) (car b))
                          (< (cadr a) (cadr b))
                        (< (car a) (car b))))))
      (let ((vision-layer (car pair))
            (llm-layer (cadr pair)))
        (when (< vision-layer 0)
          (setq vision-layer (+ vision-layers vision-layer)))
        (when (< llm-layer 0)
          (setq llm-layer (+ text-layers llm-layer)))
        (push (list vision-layer llm-layer "layerwise" (length result)) result)))
    (setq result (nreverse result))
    (when (< spatial-vision 0)
      (setq spatial-vision (+ vision-layers spatial-vision)))
    (cl-loop for llm-layer in spatial for spatial-index from 0 do
             (setq result
                   (append result
                           (list (list spatial-vision llm-layer "spatial"
                                       spatial-index)))))
    (cl-stable-sort result (lambda (a b) (< (cadr a) (cadr b))))))

(defun nl-llm-convert-granite4-projector-state (global-config)
  "Return Granite4VisionMmprojModel.__init__'s projector fields from b13726."
  (let* ((projectors
          (nl-llm-convert-granite4-normalized-projector-map global-config))
         (prefix-map (make-hash-table :test 'equal))
         (vision-layers nil)
         (spatial-offsets nil))
    (cl-loop for (vision-layer _llm-layer type type-index) in projectors
             for project-index from 0 do
             (puthash (format "model.%s_projectors.%d" type type-index)
                      project-index prefix-map)
             (push vision-layer vision-layers)
             (push (if (equal type "spatial") type-index -1) spatial-offsets))
    (list :n-proj (length projectors)
          :tensor-prefix-map prefix-map
          :vision-feature-layers (nreverse vision-layers)
          :spatial-offsets (nreverse spatial-offsets))))

(defun nl-llm-convert-granite4-vision-filter-tensor-name (name)
  "Apply Granite4VisionMmprojModel.filter_tensors and its b13726 parents."
  (if (or (string-match-p "vision_model\\.head" name)
          (string-prefix-p "lm_head" name)
          (string-match-p "language_model\\." name))
      nil
    (if (string-suffix-p "e_score_correction_bias" name)
        (replace-regexp-in-string "e_score_correction_bias"
                                  "e_score_correction.bias" name t t)
      name)))

(defun nl-llm-convert--granite4-int (value)
  "Parse VALUE like Python `int' for Granite4's downsample rate."
  (let ((text (if (stringp value) (string-trim value) "")))
    (unless (string-match-p "\\`[+-]?[0-9]+\\'" text)
      (error "ValueError: invalid literal for int() with base 10: '%s'" text))
    (string-to-number text)))

(defun nl-llm-convert-granite4-vision-gguf-operations
    (hparams global-config projector-state)
  "Return Granite4VisionMmprojModel.set_gguf_parameters writer calls."
  (let* ((rate (gethash "downsample_rate" global-config :missing))
         (parts (if (stringp rate) (split-string rate "/" nil) nil))
         (eps (gethash "layer_norm_eps" hparams 1e-6))
         (image-size (gethash "image_size" hparams 384))
         (pinpoints (gethash "image_grid_pinpoints" global-config))
         (operations nil))
    (when (eq rate :missing) (error "KeyError: 'downsample_rate'"))
    (unless (stringp rate)
      (error "AttributeError: '%s' object has no attribute 'split'"
             (if (eq rate :null) "NoneType" "int")))
    (unless (= (length parts) 2)
      (error "AssertionError: Invalid 'downsample_rate' value: %s" rate))
    (setq operations
          (list (list 'add_clip_projector_type "GRANITE4_VISION")
                (list 'add_vision_attention_layernorm_eps
                      (if (eq eps :null) nil eps))
                (list 'add_vision_use_gelu t)
                (list 'add_vision_preproc_image_size
                      (if (eq image-size :null) nil image-size))
                (list 'add_vision_projector_query_side
                      (nl-llm-convert--granite4-int (car parts)))
                (list 'add_vision_projector_window_side
                      (nl-llm-convert--granite4-int (cadr parts)))
                (list 'add_vision_feature_layers
                      (plist-get projector-state :vision-feature-layers))
                (list 'add_vision_spatial_offsets
                      (plist-get projector-state :spatial-offsets))))
    (when (and pinpoints (not (eq pinpoints :null)))
      (setq operations
            (append operations
                    (list (list 'add_vision_image_grid_pinpoints
                                (apply #'append
                                       (mapcar (lambda (point)
                                                 (list (cadr point) (car point)))
                                               pinpoints)))))))
    operations))

(defun nl-llm-convert-granite4-mmproj-modify-step
    (name data bid tensor-prefix-map)
  "Apply Granite4VisionMmprojModel.modify_tensors name rewriting from b13726.
TENSOR-PREFIX-MAP is an ordered alist of projector-name prefixes to IDs."
  (let ((projector-id nil)
        (position 0)
        (matches nil))
    (catch 'matched
      (dolist (entry tensor-prefix-map)
        (when (string-prefix-p (car entry) name)
          (setq projector-id (cdr entry))
          (throw 'matched t))))
    (when projector-id
      (while (string-match "\\.\\([0-9]+\\)\\." name position)
        (push (list (match-beginning 0) (match-end 0)
                    (match-beginning 1) (match-end 1)
                    (string-to-number (match-string 1 name))) matches)
        (setq position (match-end 0)))
      (setq matches (nreverse matches))
      (unless (and (>= (length matches) 1) (<= (length matches) 2))
        (error "AssertionError: Must have at least 1 and at most 2 ids in tensor names"))
      (setq name
            (if (= (length matches) 1)
                (concat (substring name 0 (nth 2 (car matches)))
                        (number-to-string projector-id)
                        (substring name (nth 3 (car matches))))
              (concat (substring name 0 (nth 0 (car matches)))
                      (substring name (nth 3 (car matches))
                                 (nth 2 (cadr matches)))
                      (number-to-string projector-id)
                      (substring name (nth 3 (cadr matches))))))
      (setq bid projector-id))
    (list :outputs (list (cons name data)) :bid bid)))

(provide 'nl-llm-convert-granite)

;;; nl-llm-convert-granite.el ends here
