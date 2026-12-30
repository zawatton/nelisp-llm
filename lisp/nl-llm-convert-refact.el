;;; nl-llm-convert-refact.el --- Refact conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--refact-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-refact-gguf-operations (hparams block-count file-type)
  "Return RefactModel.set_gguf_parameters calls from b13726."
  (let* ((hidden (nl-llm-convert--refact-required hparams "n_embd"))
         (inner (* 4 hidden))
         (scaled (truncate (/ (* 2 inner) 3)))
         (multiple 256)
         (feed-forward (* multiple (floor (+ scaled multiple -1) multiple)))
         (context (nl-llm-convert--refact-required hparams "n_positions"))
         (heads (nl-llm-convert--refact-required hparams "n_head"))
         (epsilon (nl-llm-convert--refact-required hparams "layer_norm_epsilon")))
    (list (list 'add_context_length context)
          (list 'add_embedding_length hidden)
          (list 'add_feed_forward_length feed-forward)
          (list 'add_block_count block-count)
          (list 'add_head_count heads)
          (list 'add_head_count_kv 1)
          (list 'add_layer_norm_rms_eps epsilon)
          (list 'add_file_type file-type))))

(provide 'nl-llm-convert-refact)

;;; nl-llm-convert-refact.el ends here
