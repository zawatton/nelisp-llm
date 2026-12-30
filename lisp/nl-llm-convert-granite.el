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

(provide 'nl-llm-convert-granite)

;;; nl-llm-convert-granite.el ends here
