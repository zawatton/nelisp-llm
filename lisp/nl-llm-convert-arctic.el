;;; nl-llm-convert-arctic.el --- Arctic conversion helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'json)
(require 'nl-llm-convert-base)
(require 'nl-llm-convert-spm)

(defun nl-llm-convert-arctic-create-vocab (path hparams)
  "Create Arctic's SentencePiece vocabulary from PATH using HPARAMS.
PATH may be a model directory or tokenizer.model file.  Return a plist with
token, score, and type vectors, applying Arctic's tokenizer-config overlays."
  (let* ((model-file (if (file-directory-p path)
                         (expand-file-name "tokenizer.model" path) path))
         (directory (file-name-directory model-file))
         (model (nl-llm-convert-spm-read-model model-file))
         (pieces (plist-get model :tokens))
         (piece-scores (plist-get model :scores))
         (piece-types (plist-get model :types))
         (missing (make-symbol "missing"))
         (requested (gethash "vocab_size" hparams missing))
         (size (if (eq requested missing) (length pieces) requested))
         (tokens nil) (scores nil) (types nil)
         (config-file (expand-file-name "tokenizer_config.json" directory)))
    (unless (and (integerp size) (>= size 0))
      (error "vocab_size must be a non-negative integer"))
    (setq tokens (make-vector size nil)
          scores (make-vector size -10000.0)
          types (make-vector size 5))
    (dotimes (id size)
      (aset tokens id (format "[PAD%d]" id)))
    (dotimes (id (length pieces))
      (when (>= id size)
        (error "list assignment index out of range"))
      (aset tokens id (aref pieces id))
      (aset scores id (aref piece-scores id))
      (aset types id (aref piece-types id)))
    (when (file-exists-p config-file)
      (let* ((config (with-temp-buffer
                       (insert-file-contents config-file)
                       (json-parse-buffer :object-type 'alist :array-type 'list
                                          :false-object :false :null-object nil)))
             (decoder (nl-llm-convert--object-get config "added_tokens_decoder")))
        (when decoder
          (dolist (overlay
                   (nl-llm-convert-arctic-added-token-overlays decoder config size))
            (aset tokens (nth 0 overlay) (nth 1 overlay))
            (aset types (nth 0 overlay) (nth 2 overlay))
            (aset scores (nth 0 overlay) (nth 3 overlay))))))
    (list :tokens tokens :scores scores :types types)))

(provide 'nl-llm-convert-arctic)
;;; nl-llm-convert-arctic.el ends here
