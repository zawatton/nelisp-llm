;;; nl-llm-convert-starcoder.el --- StarCoder conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-starcoder-gguf-operations (hparams block-count file-type)
  "Return StarCoderModel.set_gguf_parameters calls from b13726."
  (let ((missing (make-symbol "missing")))
    (cl-labels ((required (key)
                  (let ((value (gethash key hparams missing)))
                    (if (eq value missing)
                        (error "KeyError: %s" (nl-llm-convert--python-repr key))
                      value))))
      (list (list 'add_context_length (required "n_positions"))
            (list 'add_embedding_length (required "n_embd"))
            (list 'add_feed_forward_length (* 4 (required "n_embd")))
            (list 'add_block_count block-count)
            (list 'add_head_count (required "n_head"))
            (list 'add_head_count_kv 1)
            (list 'add_layer_norm_eps (required "layer_norm_epsilon"))
            (list 'add_file_type file-type)))))

(provide 'nl-llm-convert-starcoder)

;;; nl-llm-convert-starcoder.el ends here
