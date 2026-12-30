;;; nl-llm-convert-gemma.el --- Gemma conversion -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'nl-llm-convert-base)

(defun nl-llm-convert--gemma-required (hparams key)
  "Return required Hparam KEY or signal b13726's `KeyError' text."
  (let* ((missing (make-symbol "missing"))
         (value (gethash key hparams missing)))
    (if (eq value missing)
        (signal 'error (list (concat "KeyError: "
                                     (nl-llm-convert--python-repr key))))
      value)))

(defun nl-llm-convert-gemma-filter-tensor-name (name)
  "Apply b13726 GemmaModel.filter_tensors to NAME."
  (unless (equal name "lm_head.weight")
    (nl-llm-convert-filter-base-tensor-name name)))

(defun nl-llm-convert-gemma-vocab-operations ()
  "Return GemmaModel.set_vocab operations from b13726."
  '((set_vocab_sentencepiece)
    (special_vocab_init :false ("prefix" "suffix" "middle" "fsep" "eot"))
    (special_token "prefix" 67)
    (special_token "suffix" 69)
    (special_token "middle" 68)
    (special_token "fsep" 70)
    (special_token "eot" 107)
    (special_vocab_chat_template :null)
    (special_vocab_add_to_gguf)
    (add_add_space_prefix :false)))

(defun nl-llm-convert-gemma2-vocab-operations ()
  "Return Gemma2Model.set_vocab operations from b13726."
  '((set_vocab_sentencepiece)
    (add_add_space_prefix :false)))

(defun nl-llm-convert-gemma3-vocab-operations (tokenizer-model-present)
  "Return Gemma3Model.set_vocab operations for TOKENIZER-MODEL-PRESENT."
  (if (nl-llm-convert--python-truthy-p tokenizer-model-present)
      (list (list 'set_vocab_sentencepiece)
            (list 'add_add_space_prefix :false))
    (list (list 'set_vocab_gpt2))))

(defun nl-llm-convert-gemma3-norm-shift (name)
  "Return Gemma3RMSNorm's b13726 shift for tensor NAME."
  (if (string-suffix-p "norm.weight" name) 1.0 0.0))

(defun nl-llm-convert-gemma3-modify-step (name data tensor-map vocab-size)
  "Apply one Gemma3Model.modify_tensors step with resolved VOCAB-SIZE."
  (when (string-match-p "embed_tokens.weight" name)
    (setq data (cl-subseq data 0 (min vocab-size (length data)))))
  (let* ((shift (nl-llm-convert-gemma3-norm-shift name))
         (data (if (/= shift 0.0)
                   (nl-llm-convert--gemma-shift-data data shift)
                 data))
         (new-name (nl-llm-convert-map-tensor-name tensor-map name))
         (final-name (nl-llm-convert-map-tensor-name tensor-map new-name)))
    (list :outputs (list (cons final-name data)))))

(defun nl-llm-convert--gemma-shift-data (data offset)
  "Add OFFSET elementwise to list-like tensor DATA."
  (cond ((numberp data) (+ data offset))
        ((vectorp data) (mapcar (lambda (value)
                                  (nl-llm-convert--gemma-shift-data value offset))
                                (append data nil)))
        ((listp data) (mapcar (lambda (value)
                                (nl-llm-convert--gemma-shift-data value offset)) data))
        (t (signal 'error (list "TypeError: unsupported tensor data")))))

(defun nl-llm-convert-gemma-modify-step (name data tensor-map)
  "Apply one GemmaModel.modify_tensors step from b13726."
  (let* ((data (if (string-suffix-p "norm.weight" name)
                   (nl-llm-convert--gemma-shift-data data 1)
                 data))
         (new-name (nl-llm-convert-map-tensor-name tensor-map name))
         (final-name (nl-llm-convert-map-tensor-name tensor-map new-name)))
    (list :outputs (list (cons final-name data)))))

(defun nl-llm-convert-gemma-gguf-operations (hparams rope-parameters block-count file-type)
  "Return GemmaModel.set_gguf_parameters calls from b13726."
  (let* ((context (nl-llm-convert--gemma-required hparams "max_position_embeddings"))
         (embedding (nl-llm-convert--gemma-required hparams "hidden_size"))
         (feed-forward (nl-llm-convert--gemma-required hparams "intermediate_size"))
         (heads (nl-llm-convert--gemma-required hparams "num_attention_heads"))
         (missing (make-symbol "missing"))
         (kv-heads (gethash "num_key_value_heads" hparams missing))
         (kv-heads (if (eq kv-heads missing) heads kv-heads))
         (norm-epsilon (nl-llm-convert--gemma-required hparams "rms_norm_eps"))
         (head-dim (nl-llm-convert--gemma-required hparams "head_dim"))
         (rope-theta (gethash "rope_theta" rope-parameters)))
    (append
     (list (list 'add_context_length context)
           (list 'add_embedding_length embedding)
           (list 'add_block_count block-count)
           (list 'add_feed_forward_length feed-forward)
           (list 'add_head_count heads)
           (list 'add_head_count_kv kv-heads)
           (list 'add_layer_norm_rms_eps norm-epsilon)
           (list 'add_key_length head-dim)
           (list 'add_value_length head-dim)
           (list 'add_file_type file-type))
     (unless (or (null rope-theta) (eq rope-theta :null))
       (list (list 'add_rope_freq_base rope-theta))))))

(defun nl-llm-convert-gemma2-gguf-operations
    (hparams rope-parameters block-count file-type)
  "Return Gemma2Model.set_gguf_parameters calls from b13726."
  (append
   (nl-llm-convert-gemma-gguf-operations
    hparams rope-parameters block-count file-type)
   (list (list 'add_attn_logit_softcapping
               (nl-llm-convert--gemma-required hparams "attn_logit_softcapping"))
         (list 'add_final_logit_softcapping
               (nl-llm-convert--gemma-required hparams "final_logit_softcapping"))
         (list 'add_sliding_window
               (nl-llm-convert--gemma-required hparams "sliding_window")))))

(provide 'nl-llm-convert-gemma)

;;; nl-llm-convert-gemma.el ends here
