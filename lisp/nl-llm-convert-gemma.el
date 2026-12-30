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

(defun nl-llm-convert-gemma3n-without-layer-vocab (hparams function)
  "Call FUNCTION on HPARAMS with `vocab_size_per_layer_input' removed.
  Restore a non-nil value after a successful call, matching Gemma3NModel."
  (let* ((missing (make-symbol "missing"))
         (value (gethash "vocab_size_per_layer_input" hparams missing))
         (remove (and (not (eq value missing)) value)))
    (when remove
      (remhash "vocab_size_per_layer_input" hparams))
    (let ((result (funcall function hparams)))
      (when remove
        (puthash "vocab_size_per_layer_input" value hparams))
      result)))

(defun nl-llm-convert-gemma3n-vocab-operations (hparams tokenizer-model-present)
  "Return Gemma3NModel.set_vocab operations from b13726 on HPARAMS.
TOKENIZER-MODEL-PRESENT selects the inherited Gemma3 tokenizer branch."
  (nl-llm-convert-gemma3n-without-layer-vocab
   hparams
   (lambda (_effective-hparams)
     (nl-llm-convert-gemma3-vocab-operations tokenizer-model-present))))

(defun nl-llm-convert-gemma3n-init-state (hparams)
  "Apply Gemma3NModel's custom __init__ invariant to HPARAMS.
Return the initially empty three-slot AltUp projection groups."
  (let ((count (nl-llm-convert--gemma-required hparams "altup_num_inputs")))
    (unless (and (numberp count) (= count 4))
      (error "AssertionError: Current conversion only supports 4 altup inputs"))
    (list :altup-proj (list nil nil nil)
          :altup-unembd (list nil nil nil))))

(defun nl-llm-convert--normal-icdf (probability)
  "Return the standard normal inverse CDF for float32 PROBABILITY.
This uses Acklam's rational approximation; PyTorch and this approximation may
differ by one float32 ULP, as documented for Gemma3n activation sparsity."
  (let* ((p (nl-llm-convert--float32 probability))
         (a [-39.6968302866538 220.946098424521 -275.928510446969
             138.357751867269 -30.6647980661472 2.50662827745924])
         (b [-54.4760987982241 161.585836858041 -155.698979859887
             66.8013118877197 -13.2806815528857])
         (c [-0.00778489400243029 -0.322396458041136 -2.40075827716184
             -2.54973253934373 4.37466414146497 2.93816398269878])
         (d [0.00778469570904146 0.32246712907004 2.445134137143
             3.75440866190742])
         (low 0.02425) result)
    (cond
     ((<= p 0.0) (setq result -1.0e30))
     ((>= p 1.0) (setq result 1.0e30))
     ((< p low)
      (let ((q (sqrt (* -2.0 (log p)))))
        (setq result
              (/ (+ (* (+ (* (+ (* (+ (* (+ (* (aref c 0) q) (aref c 1)) q)
                                      (aref c 2)) q) (aref c 3)) q)
                           (aref c 4)) q) (aref c 5))
                 (+ (* (+ (* (+ (* (+ (* (aref d 0) q) (aref d 1)) q)
                                      (aref d 2)) q) (aref d 3)) q) 1.0)))))
     ((> p (- 1.0 low))
      (let ((q (sqrt (* -2.0 (log (- 1.0 p))))))
        (setq result
              (- (/ (+ (* (+ (* (+ (* (+ (* (+ (* (aref c 0) q) (aref c 1)) q)
                                         (aref c 2)) q) (aref c 3)) q)
                              (aref c 4)) q) (aref c 5))
                       (+ (* (+ (* (+ (* (+ (* (aref d 0) q) (aref d 1)) q)
                                         (aref d 2)) q) (aref d 3)) q) 1.0))))))
     (t
      (let* ((q (- p 0.5)) (r (* q q)))
        (setq result
              (/ (* (+ (* (+ (* (+ (* (+ (* (+ (* (aref a 0) r) (aref a 1)) r)
                                            (aref a 2)) r) (aref a 3)) r)
                                 (aref a 4)) r) (aref a 5)) q)
                 (+ (* (+ (* (+ (* (+ (* (+ (* (aref b 0) r) (aref b 1)) r)
                                            (aref b 2)) r) (aref b 3)) r)
                                 (aref b 4)) r) 1.0))))))
    (nl-llm-convert--float32 result)))

(defun nl-llm-convert-gemma3n-gguf-operations
    (hparams block-count rope-parameters file-type)
  "Return Gemma3NModel.set_gguf_parameters calls from b13726."
  (let ((operations (nl-llm-convert-gemma3-gguf-operations
                     hparams block-count rope-parameters file-type))
        (sparsity (nl-llm-convert--gemma-required
                   hparams "activation_sparsity_pattern"))
        (layer-types (nl-llm-convert--gemma-required hparams "layer_types")))
    (append operations
            (list (list 'add_altup_active_idx
                        (nl-llm-convert--gemma-required hparams "altup_active_idx"))
                  (list 'add_altup_num_inputs
                        (nl-llm-convert--gemma-required hparams "altup_num_inputs"))
                  (list 'add_embedding_length_per_layer_input
                        (nl-llm-convert--gemma-required
                         hparams "hidden_size_per_layer_input"))
                  (list 'add_shared_kv_layers
                        (nl-llm-convert--gemma-required hparams "num_kv_shared_layers"))
                  (list 'add_activation_sparsity_scale
                        (mapcar #'nl-llm-convert--normal-icdf sparsity))
                  (list 'add_sliding_window_pattern
                        (mapcar (lambda (type) (if (equal type "sliding_attention") t :false))
                                layer-types))))))

(defun nl-llm-convert-gemma3n-stack-matrices (matrices)
  "Apply Gemma3NModel._stack_matrices to TENSOR plist MATRICES.
Each tensor has :shape and :data. Return nil if any tensor has zero elements;
otherwise return a stacked tensor plist with a new leading dimension."
  (let ((nonempty
         (cl-every
          (lambda (matrix)
            (> (let ((shape (plist-get matrix :shape)))
                 (if shape (apply #'* shape) 1))
               0))
          matrices)))
    (when nonempty
      (unless matrices
        (error "RuntimeError: stack expects a non-empty TensorList"))
      (let* ((shape (plist-get (car matrices) :shape))
             (mismatch
              (cl-position-if-not
               (lambda (matrix) (equal (plist-get matrix :shape) shape))
               matrices)))
        (when mismatch
          (let ((other-shape (plist-get (nth mismatch matrices) :shape)))
            (error "RuntimeError: stack expects each tensor to be equal size, but got %s at entry 0 and %s at entry %d"
                   (format "[%s]" (mapconcat #'number-to-string shape ", "))
                   (format "[%s]" (mapconcat #'number-to-string other-shape ", "))
                   mismatch)))
        (list :shape (cons (length matrices) shape)
              :data (mapcar (lambda (matrix) (copy-tree (plist-get matrix :data)))
                            matrices))))))

(defun nl-llm-convert-gemma3n-modify-step
    (name tensor tensor-map hparams state)
  "Apply one Gemma3NModel.modify_tensors step from b13726.
TENSOR is a plist with :shape and :data. STATE stores pending AltUp matrix
groups under :altup-proj and :altup-unembd. Return :outputs and :state."
  (let* ((shape (plist-get tensor :shape))
         (data (plist-get tensor :data))
         (state (copy-tree state))
         (missing (make-symbol "missing"))
         (vocab-size (gethash "vocab_size" hparams missing)))
    (when (eq vocab-size missing) (setq vocab-size 262400))
    (cond
     ((or (string-match-p "embed_tokens\\.weight" name)
          (string-match-p "embed_tokens_per_layer" name))
      (let ((current-size (car shape)))
        (when (< current-size vocab-size)
          (let ((padding-size (- vocab-size current-size))
                (width (cadr shape)))
            (setq data
                  (append data
                          (make-list padding-size (make-list width 0))))
            (setq shape (list vocab-size width)))))
      (list :outputs
            (list (cons (nl-llm-convert-map-tensor-name tensor-map name)
                        (list :shape shape :data data)))
            :state state))
     ((string-match-p "altup_unembed_projections" name)
      (let ((index (cond ((string-match-p "\\.0\\." name) 0)
                         ((string-match-p "\\.1\\." name) 1)
                         ((string-match-p "\\.2\\." name) 2))))
        (unless index (error "ValueError: Unknown name: %s" name))
        (let* ((group (or (plist-get state :altup-unembd) (list nil nil nil)))
               (group (copy-sequence group)))
          (setf (nth index group) (list :shape shape :data data))
          (setq state (plist-put state :altup-unembd group))
          (let ((stacked (and (cl-every #'identity group)
                              (nl-llm-convert-gemma3n-stack-matrices group))))
            (list :outputs
                  (if stacked
                      (list (cons
                             (nl-llm-convert-map-tensor-name
                              tensor-map "model.altup_unembed_projections.weight")
                             stacked))
                    nil)
                  :state state)))))
     ((string-match-p "altup_projections" name)
      (let ((index (cond ((string-match-p "\\.0\\." name) 0)
                         ((string-match-p "\\.1\\." name) 1)
                         ((string-match-p "\\.2\\." name) 2))))
        (unless index (error "ValueError: Unknown name: %s" name))
        (let* ((group (or (plist-get state :altup-proj) (list nil nil nil)))
               (group (copy-sequence group)))
          (setf (nth index group) (list :shape shape :data data))
          (setq state (plist-put state :altup-proj group))
          (let ((stacked (and (cl-every #'identity group)
                              (nl-llm-convert-gemma3n-stack-matrices group))))
            (list :outputs
                  (if stacked
                      (list (cons
                             (nl-llm-convert-map-tensor-name
                              tensor-map "model.altup_projections.weight")
                             stacked))
                    nil)
                  :state state)))))
     (t
      (list :outputs
            (list (cons (nl-llm-convert-map-tensor-name tensor-map name)
                        (list :shape shape :data data)))
            :state state)))))

(defun nl-llm-convert-gemma3-gguf-operations
    (hparams block-count rope-parameters file-type)
  "Return Gemma3Model.set_gguf_parameters calls from b13726."
  (let* ((operations
          (nl-llm-convert-text-gguf-operations
           hparams block-count rope-parameters file-type))
         (missing (make-symbol "missing"))
         (attn-softcap (gethash "attn_logit_softcapping" hparams :null))
         (final-softcap (gethash "final_logit_softcapping" hparams missing))
         (window-pattern (gethash "sliding_window_pattern" hparams missing))
         (full-rope (gethash "full_attention" rope-parameters rope-parameters))
         (rope-theta (gethash "rope_theta" full-rope missing)))
    (unless (or (null attn-softcap) (eq attn-softcap :null))
      (error "AssertionError: "))
    (setq operations
          (append
           operations
           (list (list 'add_context_length
                       (gethash "max_position_embeddings" hparams 131072))
                 (list 'add_head_count
                       (gethash "num_attention_heads" hparams 8))
                 (list 'add_layer_norm_rms_eps
                       (gethash "rms_norm_eps" hparams 1e-6))
                 (list 'add_key_length (gethash "head_dim" hparams 256))
                 (list 'add_value_length (gethash "head_dim" hparams 256))
                 (list 'add_rope_freq_base
                       (if (eq rope-theta missing) 1000000.0 rope-theta)))))
    (unless (eq final-softcap missing)
      (when (nl-llm-convert--python-truthy-p final-softcap)
        (setq operations
              (append operations
                      (list (list 'add_final_logit_softcapping final-softcap))))))
    (unless (or (eq window-pattern t)
                (and (numberp window-pattern) (= window-pattern 1)))
      (let ((window (gethash "sliding_window" hparams missing)))
        (when (eq window missing)
          (error "KeyError: %ssliding_window%s" (string 39) (string 39)))
        (setq operations
              (append operations (list (list 'add_sliding_window window))))))
    (append operations
            (list (list 'add_head_count_kv
                        (gethash "num_key_value_heads" hparams 4))))))

(defun nl-llm-convert-embedding-gemma-gguf-operations
    (hparams block-count rope-parameters file-type original-config
             dense-enabled dense-dimensions modules pooling-configs embedding-config)
  "Return EmbeddingGemma.set_gguf_parameters calls from b13726.
ORIGINAL-CONFIG is its root config.json object.  DENSE-DIMENSIONS is an
ordered list of (PREFIX INPUT-SIZE OUTPUT-SIZE) rows.  MODULES,
POOLING-CONFIGS, and EMBEDDING-CONFIG are inputs for the inherited pooling
metadata lookup."
  (let* ((operations (nl-llm-convert-gemma3-gguf-operations
                      hparams block-count rope-parameters file-type))
         (missing (make-symbol "missing"))
         (original-window (gethash "sliding_window" original-config missing))
         (configured-window (gethash "sliding_window" hparams missing)))
    (when (eq modules :null) (setq modules nil))
    (when (eq embedding-config :null) (setq embedding-config nil))
    (when (or (eq original-window missing) (eq original-window :null))
      (error "sliding_window not found in model config - this is required for the model"))
    (when (eq configured-window missing)
      (error "%ssliding_window%s" (string 39) (string 39)))
    (setq operations
          (append operations (list (list 'add_sliding_window original-window))))
    (when (nl-llm-convert--python-truthy-p dense-enabled)
      (dolist (dimensions dense-dimensions)
        (setq operations
              (append operations
                      (list (list 'add_dense_features_dims
                                  (nth 0 dimensions)
                                  (nth 1 dimensions)
                                  (nth 2 dimensions)))))))
    (append operations
            (nl-llm-convert-pooling-operations
             modules pooling-configs embedding-config hparams))))

(defun nl-llm-convert-embedding-gemma-dense-prefix (module-path)
  "Return EmbeddingGemma._get_dense_prefix for MODULE-PATH."
  (if (equal module-path "2_Dense") "dense_2" "dense_3"))

(defun nl-llm-convert-embedding-gemma-extra-tensors (module-tensors tensor-map)
  "Return EmbeddingGemma.generate_extra_tensors outputs.
MODULE-TENSORS is an ordered list of (MODULE-PATH . TENSORS) entries, where
each TENSORS value is an ordered list of (SOURCE-NAME . DATA) entries."
  (let (outputs)
    (dolist (module module-tensors)
      (let ((prefix (nl-llm-convert-embedding-gemma-dense-prefix (car module))))
        (dolist (tensor (cdr module))
          (let ((name (car tensor)) (data (cdr tensor)))
            (when (string-suffix-p ".weight" name)
              (let* ((source-name
                      (replace-regexp-in-string "linear" prefix name t t))
                     (new-name
                      (nl-llm-convert-map-tensor-name tensor-map source-name)))
                (push (cons new-name (copy-tree data)) outputs)))))))
    (nreverse outputs)))

(defun nl-llm-convert-embedding-gemma-init-dense
    (enabled modules model-files module-configs)
  "Apply EmbeddingGemma.__init__ dense-module discovery from b13726.
MODULES is decoded modules.json data or nil. MODEL-FILES is an ordered list
of module paths whose model.safetensors exists. MODULE-CONFIGS maps module
paths to decoded config.json objects. Return `(:module-paths PATHS
:dense-features-dims DIMENSIONS)'."
  (let ((module-paths nil)
        (dimensions nil)
        (missing (make-symbol "missing")))
    (when (and (nl-llm-convert--python-truthy-p enabled)
               modules (not (eq modules :null)))
      (dolist (module modules)
        (let ((type (if (hash-table-p module)
                        (gethash "type" module missing)
                      missing)))
          (when (eq type missing) (error "%stype%s" (string 39) (string 39)))
          (unless (stringp type)
            (error "AttributeError: %s%s%s object has no attribute %sendswith%s"
                   (string 39) (type-of type) (string 39) (string 39) (string 39)))
          (when (string-suffix-p "Dense" type)
            (let ((path (gethash "path" module missing)))
              (when (eq path missing) (error "%spath%s" (string 39) (string 39)))
              (when (member path model-files)
                (setq module-paths (append module-paths (list path)))
                (let ((config (gethash path module-configs missing)))
                  (unless (eq config missing)
                    (let ((input (gethash "in_features" config missing))
                          (output (gethash "out_features" config missing)))
                      (when (eq input missing)
                        (error "%sin_features%s" (string 39) (string 39)))
                      (when (eq output missing)
                        (error "%sout_features%s" (string 39) (string 39)))
                      (unless (or (eq input :null) (eq output :null))
                        (let ((old (assoc-string
                                    (nl-llm-convert-embedding-gemma-dense-prefix path)
                                    dimensions)))
                          (if old
                              (setcdr old (list input output))
                            (setq dimensions
                                  (append dimensions
                                          (list (cons
                                                 (nl-llm-convert-embedding-gemma-dense-prefix
                                                  path)
                                                 (list input output)))))))))))))))))
    (list :module-paths module-paths :dense-features-dims dimensions)))

(defun nl-llm-convert-gemma3-vision-filter-tensor-name (name)
  "Apply Gemma3VisionModel.filter_tensors from b13726 to NAME."
  (unless (string-match-p "vision_model\\.head\\." name)
    (when (or (string-prefix-p "multi_modal_projector." name)
              (string-prefix-p "vision_tower." name)
              (string-prefix-p "multimodal_projector." name)
              (string-prefix-p "vision_model." name))
      (nl-llm-convert-mmproj-filter-tensor-name
       (replace-regexp-in-string "_weight" ".weight" name t t)))))

(defun nl-llm-convert-gemma3-vision-force-quant
    (name new-name bid n-dims architecture fp8-preserved fp8-dequantized fp8-as-q8)
  "Apply Gemma3VisionModel.tensor_force_quant from b13726."
  (cond ((string-match-p "input_projection" name) "F16")
        ((string-match-p "\\.embeddings\\." name) "F32")
        (t (nl-llm-convert-tensor-force-quant
            architecture name new-name bid n-dims fp8-preserved
            fp8-dequantized
            (nl-llm-convert--python-truthy-p fp8-as-q8)))))

(defun nl-llm-convert-gemma3-vision-gguf-operations
    (file-type vision-hparams n-embd-text block-count preprocessor-config)
  "Return Gemma3VisionModel.set_gguf_parameters calls from b13726."
  (ignore block-count)
  (let* ((operations
          (nl-llm-convert-mmproj-gguf-operations
           file-type t nil vision-hparams nil n-embd-text
           '("n_layers" "num_hidden_layers" "n_layer" "num_layers" "depth"
             "layers" "encoder_layers" "vt_num_hidden_layers")
           nil preprocessor-config nil nil))
         (image-sequence (gethash "image_seq_length" preprocessor-config 256))
         (image-size (nl-llm-convert--gemma-required vision-hparams "image_size"))
         (patch-size (nl-llm-convert--gemma-required vision-hparams "patch_size"))
         (per-side (truncate (sqrt image-sequence))))
    (when (= patch-size 0)
      (error "ZeroDivisionError: integer division or modulo by zero"))
    (when (= per-side 0)
      (error "ZeroDivisionError: integer division or modulo by zero"))
    (let* ((patch-count (floor (/ (float image-size) patch-size)))
           (scale (floor (/ (float patch-count) per-side))))
    (setq operations
          (append operations
                  (list (list 'add_clip_projector_type "gemma3")
                        (list 'add_vision_attention_layernorm_eps
                              (gethash "layer_norm_eps" vision-hparams 1e-6))
                        (list 'add_vision_use_gelu t))))
    (when (and (> scale 0) (/= scale 4))
      (setq operations
            (append operations
                    (list (list 'add_vision_projector_scale_factor scale)))))
    operations)))

(defun nl-llm-convert-gemma3-modify-step (name data tensor-map vocab-size)
  "Apply one Gemma3Model.modify_tensors step with resolved VOCAB-SIZE."
  (when (string-match-p "embed_tokens.weight" name)
    (setq data (cl-subseq data 0 (min vocab-size (length data)))))
  (let* ((shift (nl-llm-convert-gemma3-norm-shift name))
         (data (if (/= shift 0.0)
                   (nl-llm-convert--gemma-shift-data data shift)
                 data))
         (new-name (nl-llm-convert-map-tensor-name tensor-map name)))
    (list :outputs (list (cons new-name data)))))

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
         (new-name (nl-llm-convert-map-tensor-name tensor-map name)))
    (list :outputs (list (cons new-name data)))))

(defun nl-llm-convert-gemma3-vision-modify-step (name data tensor-map)
  "Apply Gemma3VisionModel.modify_tensors and ModelBase mapping."
  (let* ((data (if (string-match-p "soft_emb_norm.weight" name)
                   (nl-llm-convert--gemma-shift-data data 1)
                 data))
         (new-name (nl-llm-convert-map-tensor-name tensor-map name)))
    (list :outputs (list (cons new-name data)))))

(defun nl-llm-convert-gemma3n-filter-tensor-name (name)
  "Apply Gemma3NModel.filter_tensors from b13726 to NAME."
  (when (string-suffix-p "_scale" name)
    (setq name (concat name ".weight")))
  (nl-llm-convert-filter-text-tensor-name name))

(defun nl-llm-convert-gemma3n-norm-shift (_name)
  "Return the b13726 Gemma3NModel norm shift, zero for all tensor names."
  0.0)

(defun nl-llm-convert-gemma4-norm-shift (_name)
  "Return the b13726 Gemma4Model norm shift, zero for all tensor names."
  0.0)

(defun nl-llm-convert-gemma4-vocab-operations
    (token-rows vocab-size special-vocab-operations)
  "Return Gemma4Model.set_vocab calls for decoded TOKEN-ROWS.
Each row is (TEXT SCORE TOKEN-TYPE); SPECIAL-VOCAB-OPERATIONS are calls
produced by the common `SpecialVocab.add_to_gguf' port."
  (unless (= (length token-rows) vocab-size)
    (error "AssertionError: "))
  (let* ((visible '("<|channel>" "<channel|>" "<|tool_call>" "<tool_call|>"
                    "<|tool_response>" "<tool_response|>" "<|\"|>"))
         (tokens (mapcar #'car token-rows))
         (scores (mapcar #'cadr token-rows))
         (types (mapcar (lambda (row)
                          (if (member (car row) visible) 4 (nth 2 row)))
                        token-rows)))
    (append
     (list (list 'add_tokenizer_model "gemma4")
           (list 'add_token_list tokens)
           (list 'add_token_scores scores)
           (list 'add_token_types types))
     special-vocab-operations
     (list (list 'add_add_space_prefix :false)
           (list 'add_add_bos_token t)))))

(defun nl-llm-convert-gemma4-gguf-operations
    (hparams block-count rope-parameters file-type)
  "Return Gemma4Model.set_gguf_parameters calls from b13726."
  (let* ((operations (nl-llm-convert-gemma3-gguf-operations
                      hparams block-count rope-parameters file-type))
         (shared (nl-llm-convert--gemma-required hparams "num_kv_shared_layers"))
         (layer-types (nl-llm-convert--gemma-required hparams "layer_types"))
         (swa-layers (mapcar (lambda (type) (if (equal type "sliding_attention") t :false))
                             layer-types))
         (per-layer (let ((value (gethash "per_layer_config" hparams)))
                      (unless (eq value :null) value)))
         (head-full (let ((value (gethash "global_head_dim" hparams)))
                      (unless (eq value :null) value)))
         (head-swa (nl-llm-convert--gemma-required hparams "head_dim"))
         (n-ff (gethash "intermediate_size" hparams))
         (double-wide (nl-llm-convert--python-truthy-p
                       (gethash "use_double_wide_mlp" hparams :false)))
         (full-kv (let ((value (gethash "num_global_key_value_heads" hparams)))
                    (unless (eq value :null) value)))
         (swa-kv (let ((value (gethash "num_key_value_heads" hparams)))
                   (unless (eq value :null) value))))
    (when (and (null head-full) per-layer)
      (maphash
       (lambda (layer-index layer-config)
         (when (null head-full)
           (let ((index (if (stringp layer-index)
                            (string-to-number layer-index)
                          layer-index)))
             (unless (numberp index)
               (error "ValueError: invalid literal for int() with base 10: %s"
                      (nl-llm-convert--python-repr layer-index)))
             (when (and (< index (length layer-types))
                        (>= index 0)
                        (equal (nth index layer-types) "full_attention")
                        (hash-table-p layer-config)
                        (gethash "head_dim" layer-config))
               (setq head-full (gethash "head_dim" layer-config))))))
       per-layer))
    (unless head-full (error "AssertionError: "))
    (setq operations
          (append operations
                  (list (list 'add_shared_kv_layers shared)
                        (list 'add_embedding_length_per_layer_input
                              (let ((value (gethash "hidden_size_per_layer_input" hparams)))
                                (if (nl-llm-convert--python-truthy-p value) value 0)))
                        (list 'add_sliding_window_pattern swa-layers)
                        (list 'add_key_length head-full)
                        (list 'add_value_length head-full)
                        (list 'add_key_length_swa head-swa)
                        (list 'add_value_length_swa head-swa))))
    (let ((expert-size (nl-llm-convert-find-hparam
                        hparams '("expert_intermediate_size" "moe_intermediate_size") t)))
      (when expert-size
        (setq operations
              (append operations (list (list 'add_expert_feed_forward_length expert-size))))))
    (when double-wide
      (let* ((first-shared (- block-count shared))
             (sizes (cl-loop for index below block-count
                             collect (if (< index first-shared) n-ff (* n-ff 2)))))
        (setq operations (append operations (list (list 'add_feed_forward_length sizes))))))
    (when (and (null full-kv) per-layer)
      (maphash
       (lambda (layer-index layer-config)
         (when (null full-kv)
           (let ((index (if (stringp layer-index)
                            (string-to-number layer-index)
                          layer-index)))
             (unless (numberp index)
               (error "ValueError: invalid literal for int() with base 10: %s"
                      (nl-llm-convert--python-repr layer-index)))
             (when (and (< index (length layer-types))
                        (>= index 0)
                        (equal (nth index layer-types) "full_attention")
                        (hash-table-p layer-config)
                        (gethash "num_key_value_heads" layer-config))
               (setq full-kv (gethash "num_key_value_heads" layer-config))))))
       per-layer))
    (when (and full-kv swa-kv)
      (setq operations
            (append operations
                    (list (list 'add_head_count_kv
                                (mapcar (lambda (is-swa)
                                          (if (eq is-swa t) swa-kv full-kv))
                                        swa-layers))))))
    (let* ((partial (gethash "partial_rotary_factor" rope-parameters 1.0))
           (rotary-swa (truncate (* head-swa partial))))
      (append operations
              (list (list 'add_rope_dimension_count (truncate head-full))
                    (list 'add_rope_dimension_count_swa rotary-swa))))))

(defun nl-llm-convert-gemma4-extra-tensor (hparams)
  "Return Gemma4Model.generate_extra_tensors output from HPARAMS."
  (let* ((rope-parameters (nl-llm-convert--gemma-required hparams "rope_parameters"))
         (full (nl-llm-convert--gemma-required rope-parameters "full_attention"))
         (rope-type (nl-llm-convert--gemma-required full "rope_type"))
         (per-layer (let ((value (gethash "per_layer_config" hparams)))
                      (unless (eq value :null) value)))
         (head-full (let ((value (gethash "global_head_dim" hparams)))
                      (unless (eq value :null) value)))
         (layer-types (gethash "layer_types" hparams nil)))
    (unless (equal rope-type "proportional")
      (error "AssertionError: "))
    (when (and (null head-full) per-layer)
      (maphash
       (lambda (layer-index layer-config)
         (when (null head-full)
           (let ((index (if (stringp layer-index)
                            (string-to-number layer-index) layer-index)))
             (when (and (numberp index) (< index (length layer-types))
                        (equal (nth index layer-types) "full_attention")
                        (hash-table-p layer-config)
                        (gethash "head_dim" layer-config))
               (setq head-full (gethash "head_dim" layer-config))))))
       per-layer))
    (unless head-full (error "AssertionError: "))
    (let* ((partial (nl-llm-convert--gemma-required full "partial_rotary_factor"))
           (rotated (truncate (/ (* head-full partial) 2)))
           (unrotated (- (truncate (/ head-full 2)) rotated)))
      (list :name "rope_freqs"
            :data (append (make-list rotated 1.0)
                          (make-list unrotated 1e30))))))

(defun nl-llm-convert-gemma4-filter-tensor-name (name)
  "Apply Gemma4Model.filter_tensors from b13726 to NAME."
  (when (or (string-suffix-p "per_dim_scale" name)
            (string-suffix-p "layer_scalar" name))
    (setq name (concat name ".weight")))
  (when (and (string-match-p "\\.experts\\." name)
             (not (cl-some (lambda (suffix) (string-suffix-p suffix name))
                           '(".weight" ".weight_scale" ".weight_scale_2" ".input_scale"))))
    (setq name (concat name ".weight")))
  (nl-llm-convert-filter-base-tensor-name name))

(defun nl-llm-convert-gemma4-modify-step (name data tensor-map bid)
  "Apply one Gemma4Model.modify_tensors step from b13726."
  (cond
   ((string-suffix-p "router.scale" name)
    (when (or (null bid) (eq bid :null)) (error "AssertionError: "))
    (list :outputs
          (list (cons (format "blk.%s.ffn_gate_inp.scale" bid) data))))
   ((string-match-p "\\.per_expert_scale" name)
    (when (or (null bid) (eq bid :null)) (error "AssertionError: "))
    (list :outputs
          (list (cons (format "blk.%s.ffn_down_exps.scale" bid) data))))
   (t (list :outputs
            (list (cons (nl-llm-convert-map-tensor-name tensor-map name) data))))))

(defun nl-llm-convert--gemma4-scale-multiply (data scalar)
  "Multiply nested DATA by float SCALAR with float32 tensor arithmetic."
  (cond ((numberp data)
         (nl-llm-convert--float32 (* (nl-llm-convert--float32 data)
                                     (nl-llm-convert--float32 scalar))))
        ((vectorp data)
         (mapcar (lambda (value) (nl-llm-convert--gemma4-scale-multiply value scalar))
                 (append data nil)))
        ((listp data)
         (mapcar (lambda (value) (nl-llm-convert--gemma4-scale-multiply value scalar)) data))
        (t (error "TypeError: unsupported tensor data"))))

(defun nl-llm-convert-gemma4-nvfp4-plan (tensor-map tensor-records hparams)
  "Apply Gemma4Model._generate_nvfp4_tensors pre-scaling and base plan.
TENSOR-RECORDS contains ordered (NAME DTYPE DATA) triples."
  (let* ((configured (nl-llm-convert-find-hparam
                      hparams '("num_local_experts" "num_experts") t))
         (n-experts (if (nl-llm-convert--python-truthy-p configured) configured 0))
         (records (copy-tree tensor-records)))
    (dolist (entry (copy-sequence records))
      (let ((name (car entry)))
        (when (string-suffix-p ".router.per_expert_scale" name)
          (when (string-match "\\.layers\\.\\([0-9]+\\)\\." name)
            (let* ((layer (match-string 1 name))
                   (prefix (substring name 0 (match-end 0)))
                   (router-scale (nth 2 entry))
                   (targets (cl-loop for index below n-experts
                                     collect (concat prefix "experts." (number-to-string index)
                                                     ".down_proj.weight_scale_2")))
                   (present (mapcar (lambda (target) (assoc-string target records)) targets))
                   (present-count (cl-count-if #'identity present)))
              (when (and targets (> present-count 0) (< present-count (length targets)))
                (error "AssertionError: layer %s: partial NVFP4 quantization across experts"
                       layer))
              (when (and targets (= present-count (length targets)))
                (setq records (delete entry records))
                (cl-loop for index from 0 for scale-entry in present do
                         (let ((scalar (nth index router-scale)))
                           (setcar (nthcdr 2 scale-entry)
                                   (nl-llm-convert--gemma4-scale-multiply
                                    (nth 2 scale-entry) scalar))))))))))
    (let ((plan (nl-llm-convert-nvfp4-generate-plan tensor-map records n-experts)))
      (list :plan plan :records records))))

(defun nl-llm-convert-gemma4-dspark-filter-tensor-name (name)
  "Apply Gemma4DSparkModel.filter_tensors from b13726 to NAME."
  (unless (string-prefix-p "model." name)
    (setq name (concat "model." name)))
  (when (string-suffix-p ".layer_scalar" name)
    (setq name (concat name ".weight")))
  (setq name (replace-regexp-in-string "model\\.confidence_proj\\."
                                       "model.confidence_head.proj."
                                       name t t))
  (when (and (string-match-p "sink" name)
             (not (string-suffix-p ".weight" name)))
    (setq name (concat name ".weight")))
  (nl-llm-convert-filter-text-tensor-name name))

(defun nl-llm-convert--gemma4-dspark-map-get (object key &optional default)
  "Read KEY with Python dict.get semantics from OBJECT."
  (if (hash-table-p object)
      (gethash key object default)
    (let ((type (cond ((or (eq object :null) (null object)) "NoneType")
                      ((or (eq object t) (eq object :false)) "bool")
                      ((stringp object) "str")
                      ((integerp object) "int")
                      ((floatp object) "float")
                      ((or (listp object) (vectorp object)) "list")
                      (t "object"))))
      (error "AttributeError: '%s' object has no attribute 'get'" type))))

(defun nl-llm-convert-gemma4-dspark-init-state (hparams block-count model-tensor-names)
  "Return the fields established by b13726 Gemma4DSparkModel.__init__.
HPARAMS, BLOCK-COUNT, and MODEL-TENSOR-NAMES are the already-indexed parent
state required by the DSpark constructor. Signal the source ValueError text
for each unsupported configuration."
  (let ((missing (make-symbol "missing")))
    (unless (nl-llm-convert--python-truthy-p
             (gethash "attention_k_eq_v" hparams))
      (error "ValueError: Gemma4 DSpark currently requires attention_k_eq_v"))
    (unless (equal (gethash "layer_types" hparams)
                   (make-list block-count "full_attention"))
      (error "ValueError: Gemma4 DSpark currently requires uniform full_attention layer types"))
    (unless (equal (gethash "hidden_activation" hparams "gelu_pytorch_tanh")
                   "gelu_pytorch_tanh")
      (error "ValueError: Gemma4 DSpark currently requires hidden_activation=gelu_pytorch_tanh"))
    (when (or (nl-llm-convert--python-truthy-p (gethash "attention_bias" hparams))
              (nl-llm-convert--python-truthy-p (gethash "enable_moe_block" hparams)))
      (error "ValueError: Gemma4 DSpark attention bias and MoE are not supported"))
    (let* ((vocab-size (gethash "vocab_size" hparams missing))
           (draft-vocab (gethash "draft_vocab_size" hparams)))
      (when (eq vocab-size missing)
        (error "KeyError: 'vocab_size'"))
      (when (and (nl-llm-convert--python-truthy-p draft-vocab)
                 (not (equal draft-vocab vocab-size)))
        (error "ValueError: Gemma4 DSpark currently requires a full draft vocabulary")))
    (unless (gethash "model.lm_head.weight" model-tensor-names)
      (error "ValueError: Gemma4 DSpark requires lm_head.weight"))
    (let* ((config-value (gethash "dflash_config" hparams missing))
           (dflash-config (if (eq config-value missing)
                              (make-hash-table :test 'equal) config-value))
           (markov-type
            (nl-llm-convert--gemma4-dspark-map-get
             dflash-config "markov_head_type"
             (gethash "markov_head_type" hparams "vanilla"))))
      (unless (equal markov-type "vanilla")
        (error "ValueError: Gemma4 DSpark currently requires a vanilla Markov head"))
      (let* ((configured-rope (gethash "rope_parameters" hparams))
             (rope (if (nl-llm-convert--python-truthy-p configured-rope)
                       configured-rope
                     (let ((default (make-hash-table :test 'equal))
                           (full (make-hash-table :test 'equal)))
                       (puthash "rope_type" "proportional" full)
                       (puthash "partial_rotary_factor" 0.25 full)
                       (puthash "rope_theta" 1000000.0 full)
                       (puthash "full_attention" full default)
                       default)))
             (rope-parameters (nl-llm-convert--gemma4-dspark-map-get
                               rope "full_attention" rope))
             (rope-type (nl-llm-convert--gemma4-dspark-map-get
                         rope-parameters "rope_type")))
        (unless (member rope-type '("default" "proportional"))
          (error "ValueError: Gemma4 DSpark requires default or proportional RoPE"))
        (list :dflash-config dflash-config :rope-parameters rope-parameters)))))

(defun nl-llm-convert-gemma4-dspark-gguf-operations
    (hparams dflash-config model-tensor-names)
  "Return the GGUF writer calls made by b13726 Gemma4DSparkModel.
This covers the DSpark method body after inherited DFlash metadata calls."
  (let* ((head-dim-value (nl-llm-convert--gemma-required hparams "global_head_dim"))
         (head-dim (cond ((integerp head-dim-value) head-dim-value)
                         ((numberp head-dim-value) (truncate head-dim-value))
                         ((stringp head-dim-value) (string-to-number head-dim-value))
                         (t (error "TypeError: int() argument must be a string, a bytes-like object or a real number, not '%s'"
                                   (if (eq head-dim-value :null) "NoneType" "object")))))
         (kv-heads (nl-llm-convert--gemma-required hparams "num_global_key_value_heads"))
         (hidden-size (nl-llm-convert--gemma-required hparams "hidden_size"))
         (missing (make-symbol "missing"))
         (sample-from-anchor (gethash "sample_from_anchor" hparams missing))
         (target-layers (gethash "target_layer_ids" dflash-config missing))
         (has-confidence-head
          (if (hash-table-p model-tensor-names)
              (let (found)
                (maphash (lambda (name _value)
                           (when (string-match-p "confidence_head\\.proj" name)
                             (setq found t))) model-tensor-names)
                found)
            (cl-some (lambda (name) (string-match-p "confidence_head\\.proj" name))
                     model-tensor-names)))
         (calls nil))
    (when (eq sample-from-anchor missing) (setq sample-from-anchor t))
    (when (eq target-layers missing)
      (setq target-layers (gethash "target_layer_ids" hparams)))
    (push (list 'add_head_count_kv kv-heads) calls)
    (push (list 'add_key_length head-dim) calls)
    (push (list 'add_value_length head-dim) calls)
    (push (list 'add_rope_dimension_count head-dim) calls)
    (push (list 'add_embedding_scale (sqrt hidden-size)) calls)
    (push (list 'add_attention_scale 1.0) calls)
    (push (list 'add_hidden_act "gelu_pytorch_tanh") calls)
    (push (list 'add_sample_from_anchor sample-from-anchor) calls)
    (unless (nl-llm-convert--python-truthy-p target-layers)
      (error "ValueError: Gemma4 DSpark requires target_layer_ids"))
    (push (list 'add_has_confidence_head (if has-confidence-head t :false)) calls)
    (when (nl-llm-convert--python-truthy-p
           (gethash "final_logit_softcapping" hparams))
      (error "ValueError: Gemma4 DSpark logit softcapping is not supported"))
    (when (nl-llm-convert--python-truthy-p (gethash "use_swa" dflash-config))
      (let ((window (nl-llm-convert--gemma-required dflash-config "swa_window_size")))
        (when (<= window 0)
          (error "ValueError: Gemma4 DSpark swa_window_size must be positive"))))
    (nreverse calls)))

(defun nl-llm-convert-gemma4-dspark-extra-tensor (hparams rope-parameters)
  "Return Gemma4DSparkModel.generate_extra_tensors output from b13726."
  (let* ((missing (make-symbol "missing"))
         (rope-type (gethash "rope_type" rope-parameters missing)))
    (when (eq rope-type missing)
      (error "KeyError: 'rope_type'"))
    (when (equal rope-type "proportional")
    (let* ((head-value (nl-llm-convert--gemma-required hparams "global_head_dim"))
           (head-dim (cond ((eq head-value t) 1)
                           ((eq head-value :false) 0)
                           ((integerp head-value) head-value)
                           ((numberp head-value) (truncate head-value))
                           ((stringp head-value) (string-to-number head-value))
                           (t (error "TypeError: int() argument must be a string, a bytes-like object or a real number, not '%s'"
                                     (if (eq head-value :null) "NoneType" "object")))))
           (missing (make-symbol "missing"))
           (fraction-value (gethash "partial_rotary_factor" rope-parameters missing)))
      (when (eq fraction-value missing) (setq fraction-value 0.25))
      (when (eq fraction-value t) (setq fraction-value 1))
      (when (eq fraction-value :false) (setq fraction-value 0))
      (unless (numberp fraction-value)
        (error "ValueError: Gemma4 DSpark partial_rotary_factor must be numeric"))
      (let* ((fraction (float fraction-value))
             (rotated (truncate (/ (* head-dim fraction) 2))))
        (unless (and (> fraction 0.0) (<= fraction 1.0)
                     (= (* head-dim fraction) (* 2 rotated)))
          (error "ValueError: Gemma4 DSpark rotary dimension count must be positive and even"))
        (list :name "rope_freqs"
              :data (append (make-list rotated 1.0)
                            (make-list (- (truncate (/ head-dim 2)) rotated) 1e30))))))))

(defun nl-llm-convert-gemma4-dspark-vocab-mask-operation (hparams dflash-config)
  "Return Gemma4DSparkModel.set_vocab's post-parent mask-token writer call."
  (let* ((missing (make-symbol "missing"))
         (mask-id (nl-llm-convert--gemma4-dspark-map-get
                   dflash-config "mask_token_id"
                   (gethash "mask_token_id" hparams)))
         (present (and (hash-table-p dflash-config)
                       (not (eq (gethash "mask_token_id" dflash-config missing)
                                missing)))))
    (when (or (null mask-id) (eq mask-id :null))
      (error "ValueError: Gemma4 DSpark requires mask_token_id"))
    (unless present (list (list 'add_mask_token_id mask-id)))))

(defun nl-llm-convert-gemma4-dspark-modify-step (name data bid)
  "Apply Gemma4DSparkModel.modify_tensors name rewrites from b13726."
  (let ((output-name
         (cond ((string-suffix-p ".post_attention_layernorm.weight" name)
                (when (or (null bid) (eq bid :null)) (error "AssertionError: "))
                (format "blk.%s.post_attention_norm.weight" bid))
               ((string-suffix-p ".pre_feedforward_layernorm.weight" name)
                (when (or (null bid) (eq bid :null)) (error "AssertionError: "))
                (format "blk.%s.ffn_norm.weight" bid))
               (t name))))
    (list :outputs (list (cons output-name data)))))

(defun nl-llm-convert-gemma4-unified-suppress-tokens (model-directory)
  "Read b13726 Gemma4UnifiedModel suppress_tokens from MODEL-DIRECTORY."
  (let ((file (expand-file-name "generation_config.json" model-directory)))
    (if (file-regular-p file)
        (let* ((config (nl-llm-convert--json-object-file file))
               (tokens (gethash "suppress_tokens" config :null)))
          tokens)
      :null)))

(defun nl-llm-convert-gemma4-unified-suppress-operations (suppress-tokens)
  "Return Gemma4UnifiedModel.set_gguf_parameters extra calls."
  (unless (eq suppress-tokens :null)
    (list (cons 'add_suppress_tokens suppress-tokens))))

(defun nl-llm-convert-gemma4-assistant-gguf-operations (hparams block-count)
  "Return Gemma4AssistantModel.set_gguf_parameters extra writer calls."
  (list (list 'add_embedding_length_out
              (nl-llm-convert--gemma-required hparams "backbone_hidden_size"))
        (list 'add_nextn_predict_layers block-count)))

(defun nl-llm-convert-gemma4-assistant-filter-tensor-name (name)
  "Apply Gemma4AssistantModel.filter_tensors to NAME."
  (unless (string-match-p (regexp-quote "masked_embedding") name)
    (nl-llm-convert-gemma4-filter-tensor-name name)))

(defun nl-llm-convert-gemma4-vision-audio-is-audio-tensor (name)
  "Apply Gemma4VisionAudioModel.is_audio_tensor from b13726 to NAME."
  (or (string-match-p (regexp-quote "audio_tower") name)
      (string-match-p (regexp-quote "embed_audio") name)))

(defun nl-llm-convert-gemma4-vision-audio-force-quant (name parent-result)
  "Apply Gemma4VisionAudioModel.tensor_force_quant rules to NAME.
PARENT-RESULT is the value returned by the inherited quantization policy."
  (if (or (and (nl-llm-convert-gemma4-vision-audio-is-audio-tensor name)
               (or (string-match-p (regexp-quote ".conv") name)
                   (and (string-match-p (regexp-quote "_conv") name)
                        (string-match-p (regexp-quote ".weight") name))))
          (string-match-p (regexp-quote "position_embedding_table") name))
      "F32"
    parent-result))

(defun nl-llm-convert-gemma4-vision-audio-gguf-operations
    (vision-hparams audio-hparams has-audio-encoder)
  "Return Gemma4VisionAudioModel.set_gguf_parameters calls after parent calls."
  (when (or (null vision-hparams) (eq vision-hparams :null))
    (error "AssertionError: "))
  (let* ((missing (make-symbol "missing"))
         (eps (gethash "layer_norm_eps" vision-hparams missing))
         (activation (gethash "hidden_activation" vision-hparams "gelu_pytorch_tanh"))
         (operations nil))
    (when (eq eps missing) (setq eps 1e-6))
    (unless (equal activation "gelu_pytorch_tanh")
      (error "AssertionError: "))
    (setq operations
          (list (list 'add_clip_vision_projector_type "gemma4v")
                (list 'add_vision_attention_layernorm_eps eps)
                (list 'add_vision_use_gelu t)))
    (when (nl-llm-convert--python-truthy-p has-audio-encoder)
      (when (or (null audio-hparams) (eq audio-hparams :null))
        (error "AssertionError: "))
      (let ((audio-eps (gethash "layer_norm_eps" audio-hparams missing))
            (mel-bins (nl-llm-convert--gemma-required audio-hparams "feat_in")))
        (when (eq audio-eps missing) (setq audio-eps 1e-6))
        (setq operations
              (append operations
                      (list (list 'add_clip_audio_projector_type "gemma4a")
                            (list 'add_audio_num_mel_bins mel-bins)
                            (list 'add_audio_attention_layernorm_eps audio-eps))))))
    operations))

(defun nl-llm-convert-gemma4-vision-audio-init-hparams (vision-hparams audio-hparams)
  "Return Gemma4VisionAudioModel post-parent configuration state."
  (when (or (null vision-hparams) (eq vision-hparams :null))
    (error "AssertionError: "))
  (puthash "image_size" 224 vision-hparams)
  (let* ((missing (make-symbol "missing"))
         (audio-truthy (nl-llm-convert--python-truthy-p audio-hparams))
         (audio-has-hidden (and (hash-table-p audio-hparams)
                                (not (eq (gethash "hidden_size" audio-hparams missing)
                                         missing)))))
    (when audio-truthy
      (puthash "feat_in" (gethash "input_feat_size" audio-hparams 128) audio-hparams)
      (when audio-has-hidden
        (let ((hidden (nl-llm-convert--gemma-required audio-hparams "hidden_size")))
          (cond ((eq hidden t) (setq hidden 1))
                ((eq hidden :false) (setq hidden 0))
                ((numberp hidden) nil)
                (t (error "TypeError: unsupported operand type(s) for *: '%s' and 'int'"
                          (if (eq hidden :null) "NoneType" "str"))))
          (puthash "intermediate_size" (* hidden 4) audio-hparams))))
    (list :vision-hparams vision-hparams :audio-hparams audio-hparams
          :has-audio-encoder (if audio-truthy t :false))))

(defun nl-llm-convert--gemma4-softplus-f32 (value)
  "Return torch float32 softplus for VALUE with PyTorch's threshold 20."
  (let ((x (nl-llm-convert--float32 value)))
    (nl-llm-convert--float32
     (if (> x 20.0)
         x
       (if (> x 0.0)
           (+ x (log (+ 1.0 (exp (- x)))))
         (log (+ 1.0 (exp x))))))))

(defun nl-llm-convert--gemma4-patch-permute (data n-embd patch-size)
  "Apply b13726 patch tensor reshape and (0,3,1,2) permutation."
  (let* ((flat (nl-llm-convert--flatten-list data))
         (source (nl-llm-convert--reshape-list
                  flat (list n-embd patch-size patch-size 3)))
         (result nil))
    (dotimes (embedding n-embd)
      (let ((channels nil))
        (dotimes (channel 3)
          (let ((rows nil))
            (dotimes (y patch-size)
              (let ((columns nil))
                (dotimes (x patch-size)
                  (push (nth channel (nth x (nth y (nth embedding source)))) columns))
                (push (nreverse columns) rows)))
            (push (nreverse rows) channels)))
        (push (nreverse channels) result)))
    (nreverse result)))

(defun nl-llm-convert-gemma4-vision-audio-modify-step
    (name data &optional tensor-map)
  "Apply Gemma4VisionAudioModel.modify_tensors transformations to NAME/DATA.
When TENSOR-MAP is non-nil, use it for the final GGUF name mapping."
  (let* ((shape (nl-llm-convert--nested-shape data))
         (data (if shape data (list data)))
         (audio (nl-llm-convert-gemma4-vision-audio-is-audio-tensor name))
         (new-name name))
    (if audio
        (progn
          (setq new-name
                (replace-regexp-in-string "model\\.audio_tower\\." "conformer."
                                          new-name t t))
          (setq new-name (replace-regexp-in-string "\\.linear\\." "."
                                                   new-name t t))
          (when (or (string-suffix-p "per_dim_key_scale" new-name)
                    (string-suffix-p "per_dim_scale" new-name))
            (setq new-name (concat new-name ".weight"))
            (setq data
                  (if (or (listp data) (vectorp data))
                      (mapcar #'nl-llm-convert--gemma4-softplus-f32
                              (nl-llm-convert--flatten-list data))
                    (list (nl-llm-convert--gemma4-softplus-f32 data)))
                  data (if shape
                           (nl-llm-convert--reshape-list data shape)
                         data)))
          (when (and (string-match-p "lconv1d.depthwise_conv1d" new-name)
                     (string-suffix-p ".weight" new-name))
            (let ((dims (nl-llm-convert--nested-shape data)))
              (unless (and (= (length dims) 3) (= (nth 1 dims) 1))
                (error "AssertionError: "))
              (setq data (nl-llm-convert--reshape-list
                          (nl-llm-convert--flatten-list data)
                          (list (car dims) (nth 2 dims))))))
          (when tensor-map
            (setq new-name
                  (nl-llm-convert-map-tensor-name
                   tensor-map new-name
                   '(".weight" ".bias" ".input_max" ".input_min"
                     ".output_max" ".output_min")))))
      (setq new-name
            (replace-regexp-in-string "model\\.vision_tower\\.encoder\\."
                                      "vision_model.model." new-name t t))
      (setq new-name (replace-regexp-in-string "\\.linear\\.weight" ".weight"
                                               new-name t t))
      (when (or (string-suffix-p "layer_scalar" new-name)
                (string-suffix-p "position_embedding_table" new-name))
        (setq new-name (concat new-name ".weight")))
      (when (string-suffix-p "patch_embedder.input_proj.weight" new-name)
        (unless (= (length shape) 2)
          (error "ValueError: not enough values to unpack (expected 2, got %s)"
                 (length shape)))
        (let* ((n-embd (car shape))
               (ksize-sq-c (cadr shape))
               (patch-size (truncate (sqrt (/ (truncate ksize-sq-c 3) 1.0)))))
          (setq data (nl-llm-convert--gemma4-patch-permute data n-embd patch-size))))
      (when tensor-map
        (setq new-name
              (nl-llm-convert-map-tensor-name
               tensor-map new-name
               '(".weight" ".bias" ".input_max" ".input_min"
                 ".output_max" ".output_min")))))
    (list :outputs (list (cons new-name data)))))

(defun nl-llm-convert-embedding-gemma2-vision-audio-modify-step
    (name data &optional tensor-map)
  "Apply EmbeddingGemma2VisionAudioModel.modify_tensors to NAME and DATA.
The model reuses Gemma4 vision/audio transforms after adding the `model.'
prefix to each incoming tensor name."
  (nl-llm-convert-gemma4-vision-audio-modify-step
   (concat "model." name) data tensor-map))

(defun nl-llm-convert-gemma4-unified-vision-audio-init-hparams
    (vision-hparams audio-hparams)
  "Return Gemma4UnifiedVisionAudioModel's post-parent hparam dictionaries."
  (when (or (null vision-hparams) (eq vision-hparams :null))
    (error "AssertionError: "))
  (when (or (null audio-hparams) (eq audio-hparams :null))
    (error "AssertionError: "))
  (let ((text-embedding (nl-llm-convert--gemma-required vision-hparams "mm_embed_dim"))
        (audio-embedding (nl-llm-convert--gemma-required audio-hparams "audio_embed_dim")))
    (puthash "hidden_size" text-embedding vision-hparams)
    (puthash "hidden_size" audio-embedding audio-hparams)
    (dolist (key '("intermediate_size" "num_layers" "num_attention_heads"))
      (puthash key 0 vision-hparams)
      (puthash key 0 audio-hparams))
    (list :vision-hparams vision-hparams :audio-hparams audio-hparams)))

(defun nl-llm-convert-gemma4-unified-mmproj-gguf-operations ()
  "Return Gemma4UnifiedVisionAudioModel projector type writer calls."
  '((add_clip_vision_projector_type "gemma4uv")
    (add_clip_audio_projector_type "gemma4ua")))

(defun nl-llm-convert--gemma4-permute-nested (data axes)
  "Permute nested DATA axes using the row-major order in AXES."
  (let* ((shape (nl-llm-convert--nested-shape data))
         (out-shape (mapcar (lambda (axis) (nth axis shape)) axes))
         (flat (nl-llm-convert--flatten-list data))
         (total (apply #'* out-shape))
         (output nil))
    (dotimes (out-flat total)
      (let ((remainder out-flat)
            (out-index (make-vector (length axes) 0))
            (in-index (make-vector (length axes) 0)))
        (dotimes (axis (length axes))
          (let* ((position (- (length axes) axis 1))
                 (dimension (nth position out-shape)))
            (aset out-index position (mod remainder dimension))
            (setq remainder (/ remainder dimension))))
        (dotimes (out-axis (length axes))
          (aset in-index (nth out-axis axes) (aref out-index out-axis)))
        (let ((input-flat 0))
          (dotimes (axis (length axes))
            (setq input-flat
                  (+ input-flat
                     (* (aref in-index axis)
                        (apply #'* (nthcdr (1+ axis) shape))))))
          (push (nth input-flat flat) output))))
    (nl-llm-convert--reshape-list (nreverse output) out-shape)))

(defun nl-llm-convert-gemma4-unified-mmproj-modify-step
    (name data vision-hparams &optional tensor-map)
  "Apply Gemma4UnifiedVisionAudioModel.modify_tensors transformations."
  (let ((shape (nl-llm-convert--nested-shape data)))
    (cond
     ((string-suffix-p "pos_embedding" name)
      (unless (= (length shape) 3) (error "ValueError: pos_embedding must be rank 3"))
      (setq name (concat name ".weight"))
      (setq data (nl-llm-convert--gemma4-permute-nested data '(1 0 2))))
     ((string-match-p (regexp-quote ".pos_norm.") name)
      (setq name (replace-regexp-in-string "\\.pos_norm\\." ".patch_ln3." name t t)))
     ((string-match-p (regexp-quote "patch_dense.weight") name)
      (let* ((missing (make-symbol "missing"))
             (patch-value (gethash "model_patch_size" vision-hparams missing))
             (patch-size (if (not (eq patch-value missing)) patch-value
                           (* (nl-llm-convert--gemma-required vision-hparams "patch_size")
                              (nl-llm-convert--gemma-required vision-hparams
                                                              "pooling_kernel_size"))))
             (patch-area (* patch-size patch-size))
             (perm nil))
        (dotimes (index (* patch-area 3))
          (let* ((channel (/ index patch-area))
                 (row (/ (% index patch-area) patch-size))
                 (column (% index patch-size)))
            (push (+ (* row patch-size 3) (* column 3) channel) perm)))
        (setq perm (nreverse perm))
        (unless (= (length shape) 2) (error "AssertionError: "))
        (setq data (mapcar (lambda (row) (mapcar (lambda (column) (nth column row)) perm))
                           data))))
     ((or (string-match-p (regexp-quote "patch_ln1.weight") name)
          (string-match-p (regexp-quote "patch_ln1.bias") name))
      (let* ((missing (make-symbol "missing"))
             (patch-value (gethash "model_patch_size" vision-hparams missing))
             (patch-size (if (not (eq patch-value missing)) patch-value
                           (* (nl-llm-convert--gemma-required vision-hparams "patch_size")
                              (nl-llm-convert--gemma-required vision-hparams
                                                              "pooling_kernel_size"))))
             (patch-area (* patch-size patch-size))
             (perm nil))
        (dotimes (index (* patch-area 3))
          (let* ((channel (/ index patch-area))
                 (row (/ (% index patch-area) patch-size))
                 (column (% index patch-size)))
            (push (+ (* row patch-size 3) (* column 3) channel) perm)))
        (setq perm (nreverse perm))
        (setq data (mapcar (lambda (row) (nth row data)) perm)))))
    (nl-llm-convert-gemma4-vision-audio-modify-step name data tensor-map)))

(defun nl-llm-convert-embedding-gemma2-init-hparams (hparams)
  "Return EmbeddingGemma2Model.__init__'s hparam mutation from b13726."
  (puthash "num_kv_shared_layers" 0 hparams)
  hparams)

(defun nl-llm-convert-embedding-gemma2-gguf-operations (hparams &optional pooling-operations)
  "Return EmbeddingGemma2Model.set_gguf_parameters extra calls."
  (append
   (list (list 'add_sliding_window
               (* 2 (nl-llm-convert--gemma-required hparams "sliding_window")))
         (list 'add_embedding_length_out
               (nl-llm-convert--gemma-required hparams "embedding_dim"))
         (list 'add_causal_attention :false))
   pooling-operations))

(defun nl-llm-convert-embedding-gemma2-extra-tensors ()
  "Return the empty extra-tensor sequence from EmbeddingGemma2Model."
  nil)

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
