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

(provide 'nl-llm-convert-granite)

;;; nl-llm-convert-granite.el ends here
