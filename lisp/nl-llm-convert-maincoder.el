;;; nl-llm-convert-maincoder.el --- Maincoder conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert-maincoder-gguf-operations (parent-operations hparams)
  "Append MaincoderModel.set_gguf_parameters metadata to PARENT-OPERATIONS."
  (let* ((missing (make-symbol "missing"))
         (head-dim (gethash "head_dim" hparams missing)))
    (if (or (eq head-dim missing) (eq head-dim :null))
        parent-operations
      (append parent-operations
              (list (list 'add_rope_dimension_count head-dim))))))

(provide 'nl-llm-convert-maincoder)

;;; nl-llm-convert-maincoder.el ends here
