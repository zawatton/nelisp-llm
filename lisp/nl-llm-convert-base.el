;;; nl-llm-convert-base.el --- HF conversion base helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-gguf)
(require 'nl-llm-convert-tensor-data)
(require 'nl-llm-convert-model-data)

(defun nl-llm-convert--python-space-p (character)
  "Return non-nil when CHARACTER is whitespace for Python `str.isspace'."
  (let ((category (get-char-code-property character 'general-category)))
    (or (memq category '(Zs Zl Zp))
        (and (>= character 9) (<= character 13))
        (and (>= character 28) (<= character 32))
        (= character #x85))))

(defun nl-llm-convert--python-numeric-p (character)
  "Return non-nil when CHARACTER belongs to a Python numeric category."
  (memq (get-char-code-property character 'general-category) '(Nd Nl No)))

(defun nl-llm-convert--unicode-decimal-text (text)
  "Convert TEXT's Unicode decimal digits and allowed underscores to ASCII.
Return nil when TEXT is not accepted by Python's decimal `int' parser."
  (let* ((characters (string-to-list text)) (result nil) (previous-digit nil)
         (pending-underscore nil) (valid t))
    (dolist (character characters)
      (let ((category (get-char-code-property character 'general-category))
            (value (get-char-code-property character 'numeric-value)))
        (cond
         ((and (eq category 'Nd) (integerp value) (<= 0 value) (< value 10))
          (when pending-underscore
            (push ?_ result)
            (setq pending-underscore nil))
          (push (+ ?0 value) result)
          (setq previous-digit t))
         ((and (= character ?_) previous-digit (not pending-underscore))
          (setq pending-underscore t previous-digit nil))
         (t (setq valid nil)))))
    (when (and valid previous-digit (not pending-underscore))
      (apply #'string (nreverse result)))))

(defun nl-llm-convert--python-int-text (text)
  "Return ASCII decimal representation for Python `int(TEXT)', or nil."
  (let* ((characters (string-to-list text))
         (start 0) (end (length characters)) (sign ""))
    (while (and (< start end) (nl-llm-convert--python-space-p
                                (nth start characters)))
      (setq start (1+ start)))
    (while (and (> end start) (nl-llm-convert--python-space-p
                                (nth (1- end) characters)))
      (setq end (1- end)))
    (when (and (< start end) (memq (nth start characters) '(?+ ?-)))
      (setq sign (string (nth start characters)) start (1+ start)))
    (let ((digits (nl-llm-convert--unicode-decimal-text
                   (apply #'string (cl-subseq characters start end)))))
      (when (and digits (> (length digits) 0)
                 (not (string-prefix-p "_" digits))
                 (not (string-suffix-p "_" digits))
                 (not (string-match-p "__" digits)))
        (concat sign (replace-regexp-in-string "_" "" digits t t))))))

(defun nl-llm-convert--python-repr (text)
  "Format TEXT like Python's repr for ordinary conversion errors."
  (let* ((quote (if (and (string-match-p "'" text)
                         (not (string-match-p "\\\"" text))) "\"" "'"))
         (escaped
          (mapconcat
           (lambda (character)
             (let ((category (get-char-code-property character 'general-category)))
               (cond ((= character ?\\) "\\\\")
                     ((= character (aref quote 0)) (concat "\\\\" quote))
                     ((= character ?\t) "\\t")
                     ((= character ?\n) "\\n")
                     ((= character ?\r) "\\r")
                     ((and (nl-llm-convert--python-space-p character)
                           (/= character ?\s))
                      (cond ((<= character #xff) (format "\\x%02x" character))
                            ((<= character #xffff) (format "\\u%04x" character))
                            (t (format "\\U%08x" character))))
                     ((memq category '(Cc Cf Cs Co Cn))
                      (cond ((<= character #xff) (format "\\x%02x" character))
                            ((<= character #xffff) (format "\\u%04x" character))
                            (t (format "\\U%08x" character))))
                     (t (string character)))))
           (string-to-list text) "")))
    (concat quote escaped quote)))

(defun nl-llm-convert--python-str (value)
  "Format common JSON scalar VALUE like Python's `str'."
  (cond ((or (null value) (eq value :null)) "None")
        ((eq value :false) "False")
        ((eq value t) "True")
        ((stringp value) value)
        ((numberp value) (format "%s" value))
        (t (format "%s" value))))

(defun nl-llm-convert-split-size-bytes (split-size)
  "Convert b13726 SPLIT-SIZE syntax to a byte count.

Decimal K, M, and G suffixes use powers of 1000, as in
`convert_hf_to_gguf.py'."
  (unless (stringp split-size)
    (error "Invalid split size: %s, must be a number, optionally followed by K, M, or G"
           split-size))
  (let* ((length (length split-size))
         (suffix (and (> length 0) (aref split-size (1- length))))
         (multiplier (pcase suffix (?K 1000) (?M 1000000) (?G 1000000000)
                       (_ 1)))
         (digits (if (> multiplier 1) (substring split-size 0 -1) split-size))
         (numeric-only (and (> length 0)
                            (cl-every #'nl-llm-convert--python-numeric-p
                                      (string-to-list digits))))
         (parsed (if (> multiplier 1)
                     (nl-llm-convert--python-int-text digits)
                   (and numeric-only
                        (nl-llm-convert--python-int-text digits)))))
    (unless parsed
      (if (or (> multiplier 1) numeric-only)
          (error "invalid literal for int() with base 10: %s"
                 (nl-llm-convert--python-repr digits))
        (error "Invalid split size: %s, must be a number, optionally followed by K, M, or G"
               split-size)))
    (let ((number (string-to-number parsed)))
      (when (< number 0)
        (error "Invalid split size: %s, must be positive" split-size))
      (* number multiplier))))

(defun nl-llm-convert--nested-architecture (config)
  "Return architecture selection from CONFIG, or nil when it is absent.

Raise the same empty-array condition as indexing the reference Python list."
  (let* ((missing (make-symbol "missing"))
         (architectures (gethash "architectures" config missing)))
    (when (and (not (eq architectures missing)) (not (eq architectures :null)))
      (cond ((consp architectures) (cons t (car architectures)))
            ((null architectures) (error "list index out of range"))
            ((and (vectorp architectures) (> (length architectures) 0))
             (cons t (aref architectures 0)))
            ((vectorp architectures) (error "list index out of range"))
            ((stringp architectures) (cons t (aref architectures 0)))
            (t (error "'architectures' object is not subscriptable"))))))

(defun nl-llm-convert-find-hparam (hparams keys &optional optional)
  "Return the first key in KEYS present in HPARAMS.

When OPTIONAL is non-nil, return nil if none are present.  Otherwise signal
the b13726 `find_hparam' missing-key message."
  (let* ((missing (make-symbol "missing")) (all-keys keys) (value missing))
    (while (and keys (eq value missing))
      (setq value (gethash (car keys) hparams missing)
            keys (cdr keys)))
    (if (eq value missing)
        (if optional nil
          (let* ((message (concat "could not find any of: ["
                                  (mapconcat
                                   (lambda (key) (format "'%s'" key))
                                   all-keys ", ") "]"))
                 (quote-char (if (and (string-match-p "'" message)
                                      (not (string-match-p "\\\"" message)))
                                 "\"" "'")))
            (error "%s%s%s" quote-char message quote-char)))
      value)))

(defun nl-llm-convert-prepare-text-hparams (hparams)
  "Apply b13726 `TextModel.__init__' hparam and RoPE normalization.
Return a plist containing :hparams, :block-count, and :rope-parameters."
  (let* ((normalized (copy-hash-table hparams))
         (text-config (gethash "text_config" normalized))
         (block-count nil) (rope-parameters nil))
    (when (and text-config (not (eq text-config :null))
               (not (eq text-config :false)))
      (unless (hash-table-p text-config)
        (error "'text_config' object is not a mapping"))
      (maphash (lambda (key value) (puthash key value normalized)) text-config))
    (setq block-count
          (nl-llm-convert-find-hparam
           normalized '("n_layers" "num_hidden_layers" "n_layer" "num_layers")))
    (setq rope-parameters
          (let* ((missing (make-symbol "missing"))
                 (candidate (gethash "rope_parameters" normalized missing))
                 (candidate (if (eq candidate missing)
                                (gethash "rope_scaling" normalized)
                              candidate)))
            (if (or (null candidate) (eq candidate :null) (eq candidate :false)
                    (equal candidate 0) (equal candidate "")
                    (and (hash-table-p candidate)
                         (= (hash-table-count candidate) 0)))
                (make-hash-table :test 'equal)
              candidate)))
    (unless (hash-table-p rope-parameters)
      (error "'rope_parameters' object has no attribute 'get'"))
    (let ((missing (make-symbol "missing"))
          (rope-theta
           (nl-llm-convert-find-hparam
            normalized '("global_rope_theta" "rope_global_theta" "rope_theta_global"
                         "rope_theta" "rotary_emb_base") t))
          (local-rope-theta
           (nl-llm-convert-find-hparam
            normalized '("local_rope_theta" "rope_local_theta" "rope_theta_local"
                         "swa_rope_theta" "rope_local_base_freq") t))
          (partial-rotary-factor
           (nl-llm-convert-find-hparam
            normalized '("partial_rotary_factor" "rope_pct" "rope_percent") t))
          (original-max
           (nl-llm-convert-find-hparam
            normalized '("original_max_position_embeddings") t)))
      (unless (or (not (eq (gethash "full_attention" rope-parameters missing) missing))
                  (not (eq (gethash "sliding_attention" rope-parameters missing) missing)))
        (when (and local-rope-theta (not (eq local-rope-theta :null)))
          (let ((sliding (make-hash-table :test 'equal)))
            (puthash "rope_theta" local-rope-theta sliding)
            (puthash "sliding_attention" sliding rope-parameters)))
        (when (and (eq (gethash "rope_theta" rope-parameters missing) missing)
                   rope-theta (not (eq rope-theta :null)))
          (puthash "rope_theta" rope-theta rope-parameters))
        (let ((rope-type (gethash "type" rope-parameters missing)))
          (when (and (eq (gethash "rope_type" rope-parameters missing) missing)
                     (not (eq rope-type missing)) (not (eq rope-type :null)))
            (puthash "rope_type" rope-type rope-parameters)))
        (when (and (eq (gethash "partial_rotary_factor" rope-parameters missing) missing)
                   partial-rotary-factor (not (eq partial-rotary-factor :null)))
          (puthash "partial_rotary_factor" partial-rotary-factor rope-parameters))
        (when (and (eq (gethash "original_max_position_embeddings" rope-parameters missing) missing)
                   original-max (not (eq original-max :null)))
          (puthash "original_max_position_embeddings" original-max rope-parameters)))
    (list :hparams normalized :block-count block-count
          :rope-parameters rope-parameters))))

(defun nl-llm-convert-validate-model-subclass (class-name has-own-model-arch)
  "Validate a ModelBase subclass named CLASS-NAME.

HAS-OWN-MODEL-ARCH represents membership of `model_arch' in the subclass's
own class dictionary, not an inherited value."
  (unless (nl-llm-convert--python-truthy-p has-own-model-arch)
    (error "TypeError: Missing property %s for %s"
           (concat (string 39) "model_arch" (string 39))
           (nl-llm-convert--python-repr class-name)))
  t)

(defun nl-llm-convert-model-registry-new ()
  "Return empty text/mmproj registry for b13726 ModelBase registrations."
  (let ((registry (make-hash-table :test 'equal)))
    (puthash "TEXT" (make-hash-table :test 'equal) registry)
    (puthash "MMPROJ" (make-hash-table :test 'equal) registry)
    registry))

(defun nl-llm-convert-model-registry-register
    (registry model-arch class-value names)
  "Register NAMES for CLASS-VALUE in REGISTRY using b13726 class routing.

MODEL-ARCH equal to `MMPROJ' routes to the mmproj table; all other model
architectures route to text.  Return CLASS-VALUE like the decorator."
  (unless names (error "AssertionError: "))
  (let ((table (gethash (if (equal model-arch "MMPROJ") "MMPROJ" "TEXT")
                        registry)))
    (dolist (name names) (puthash name class-value table)))
  class-value)

(defun nl-llm-convert-model-registry-lookup (registry architecture
                                                      &optional model-type)
  "Return ARCHITECTURE's registered class from REGISTRY.

MODEL-TYPE defaults to `TEXT'.  Missing entries signal b13726's
`NotImplementedError' message."
  (let* ((type (or model-type "TEXT"))
         (table (gethash type registry))
         (missing (make-symbol "missing"))
         (value (and table (gethash architecture table missing))))
    (if (eq value missing)
        (error "NotImplementedError: Architecture %s not supported!"
               (nl-llm-convert--python-repr architecture))
      value)))

(defun nl-llm-convert-model-registry-lines (registry)
  "Return b13726 `ModelBase.print_registered_models' log lines.

Model types are emitted in registry order, and registered architecture names
are sorted lexicographically within each type."
  (let ((lines nil))
    (dolist (type '("TEXT" "MMPROJ"))
      (let ((table (gethash type registry)))
        (push (format "%s models:" type) lines)
        (when table
          (let (names)
            (maphash (lambda (name _class) (push name names)) table)
            (dolist (name (sort names #'string<))
              (push (concat "  - " name) lines))))))
    (nreverse lines)))

(defun nl-llm-convert-textmodel-initial-state (hparams model-arch
                                                     &optional mistral-format)
  "Return b13726 TextModel.__init__ state for HPARAMS and MODEL-ARCH.

The result combines architecture selection, text-config flattening, block
count, tensor-map arguments, and RoPE normalization."
  (let* ((hf-arch (if (nl-llm-convert--python-truthy-p mistral-format) ""
                    (nl-llm-convert-get-model-architecture hparams 'text)))
         (prepared (nl-llm-convert-prepare-text-hparams hparams))
         (normalized (plist-get prepared :hparams))
         (block-count (plist-get prepared :block-count)))
    (list :hf-arch hf-arch :hparams normalized :block-count block-count
          :tensor-map-arch model-arch :tensor-map-block-count block-count
          :rope-parameters (plist-get prepared :rope-parameters))))

(defun nl-llm-convert-filter-text-tensor-name (name)
  "Apply b13726 ModelBase and TextModel tensor-name filtering to NAME.
Return the rewritten name, or nil when the tensor is multimodal and skipped."
  (let ((check-name (if (string-prefix-p "model." name)
                        (substring name (length "model.")) name)))
    (if (or (cl-some (lambda (prefix) (string-prefix-p prefix check-name))
                     '("mlp" "vit." "vpm." "siglip2." "conformer."
                       "connector." "merger." "resampler." "sound_encoder."
                       "sound_projection." "speech_embeddings."))
            (cl-some (lambda (substring) (string-match-p (regexp-quote substring) check-name))
                     '("visual." "vision." "audio." "talker." "vision_"
                       "audio_" "token2wav." "code2wav." "projector."
                       "pre_mm_projector_norm" "image_newline" "view_seperator"
                       "patch_embed" "patch_embedding" "patch_merger."
                       "patch_merge_mlp.")))
        nil
      (let ((rewritten
             (if (string-suffix-p "e_score_correction_bias" name)
                 (replace-regexp-in-string "e_score_correction_bias"
                                           "e_score_correction.bias" name t t)
               name)))
        (replace-regexp-in-string "language_model\\." "" rewritten t t)))))

(defun nl-llm-convert-bert-filter-tensor-name (name &optional parent-filter)
  "Apply the b13726 BertModel.filter_tensors rewrite to NAME.
When PARENT-FILTER is a function, pass the rewritten name through the
TextModel/ModelBase filter chain; otherwise return the BERT-local result."
  (when (string-prefix-p "bert." name)
    (setq name (substring name 5)))
  (when (string-suffix-p ".gamma" name)
    (setq name (concat (substring name 0 -6) ".weight")))
  (when (string-suffix-p ".beta" name)
    (setq name (concat (substring name 0 -5) ".bias")))
  (if (or (member name '("embeddings.position_ids" "pooler.dense.weight"
                         "pooler.dense.bias"))
          (string-prefix-p "cls.predictions" name)
          (string-prefix-p "cls.seq_relationship" name))
      nil
    (if (functionp parent-filter)
        (funcall parent-filter name)
      name)))

(defun nl-llm-convert-bert-sequence-classification-filter (name generator)
  "Apply b13726 BertForSequenceClassification.filter_tensors to NAME.
GENERATOR is retained in the returned tensor pair.  The class rewrite runs
before the inherited BertModel and TextModel tensor filters."
  (setq name (replace-regexp-in-string (regexp-quote "pooler.dense")
                                       "classifier.dense" name t t))
  (let ((filtered (nl-llm-convert-bert-filter-tensor-name
                   name #'nl-llm-convert-filter-text-tensor-name)))
    (when filtered (list filtered generator))))

(defun nl-llm-convert-bert-sequence-classification-gguf-operations
    (hparams model-tensor-names)
  "Apply b13726 BertForSequenceClassification metadata to HPARAMS.
When MODEL-TENSOR-NAMES contains `classifier.dense.weight', set the default
classifier activation to `tanh', then return the inherited BERT writer calls."
  (let* ((missing (make-symbol "missing"))
         (tensor-present
          (if (hash-table-p model-tensor-names)
              (not (eq (gethash "classifier.dense.weight" model-tensor-names missing)
                       missing))
            (member "classifier.dense.weight" model-tensor-names))))
    (when (and tensor-present
               (eq (gethash "classifier_activation" hparams missing) missing))
      (puthash "classifier_activation" "tanh" hparams))
    (nl-llm-convert-bert-gguf-operations nil nil)))

(defun nl-llm-convert-distilbert-filter-tensor-name (name)
  "Apply b13726 DistilBertModel.filter_tensors to NAME.
Strip the `distilbert.' wrapper, remove vocabulary-head tensors, and pass
remaining names through the BERT and TextModel filters."
  (when (string-prefix-p "distilbert." name)
    (setq name (substring name (length "distilbert."))))
  (unless (string-prefix-p "vocab_" name)
    (nl-llm-convert-bert-filter-tensor-name
     name #'nl-llm-convert-filter-text-tensor-name)))

(defun nl-llm-convert-roberta-filter-tensor-name (name)
  "Apply b13726 RobertaModel.filter_tensors to NAME.
Remove a leading `roberta.' prefix and pass the result through BERT and
TextModel tensor filters."
  (when (string-prefix-p "roberta." name)
    (setq name (substring name (length "roberta."))))
  (nl-llm-convert-bert-filter-tensor-name
   name #'nl-llm-convert-filter-text-tensor-name))

(defun nl-llm-convert-nomicbert-filter-tensor-name (name)
  "Apply b13726 NomicBertModel.filter_tensors to NAME.
Drop expert bias tensors and delegate all remaining names to the BERT and
TextModel filters."
  (unless (string-match-p (regexp-quote "mlp.experts.bias") name)
    (nl-llm-convert-bert-filter-tensor-name
     name #'nl-llm-convert-filter-text-tensor-name)))

(defun nl-llm-convert-nomicbert-gguf-operations (hparams moe-p)
  "Return b13726 NomicBertModel.set_gguf_parameters calls.
Append MoE interval and expert-used metadata when MOE-P is true."
  (append (nl-llm-convert-bert-gguf-operations nil nil)
          (when (nl-llm-convert--python-truthy-p moe-p)
            (list (list 'add_moe_every_n_layers
                        (gethash "moe_every_n_layers" hparams))
                  (list 'add_expert_used_count (gethash "moe_top_k" hparams))))))

(defun nl-llm-convert-nomicbert-tokenizer-xlmr-p (tokenizer-json)
  "Return b13726 NomicBertModel._is_tokenizer_xlmroberta for TOKENIZER-JSON."
  (let* ((missing (make-symbol "missing"))
         (model (gethash "model" tokenizer-json missing)))
    (when (eq model missing)
      (signal 'error (list (concat (string 39) "model" (string 39)))))
    (unless (hash-table-p model)
      (signal 'error (list (concat "'" (if (eq model :null) "NoneType" "object")
                                   "' object is not subscriptable"))))
    (let ((tokenizer-type (gethash "type" model missing)))
      (when (eq tokenizer-type missing)
        (signal 'error (list (concat (string 39) "type" (string 39)))))
      (cond ((equal tokenizer-type "Unigram") t)
            ((equal tokenizer-type "WordPiece") :false)
            (t (signal 'error
                       (list (format "unknown tokenizer: %s"
                                     (cond ((stringp tokenizer-type) tokenizer-type)
                                           ((eq tokenizer-type :null) "None")
                                           ((eq tokenizer-type :false) "False")
                                           ((eq tokenizer-type t) "True")
                                           (t (format "%s" tokenizer-type)))))))))))

(defun nl-llm-convert-nomicbert-vocab-dispatch (xlmroberta-p)
  "Return b13726 NomicBertModel.set_vocab's selected implementation call."
  (list (if (nl-llm-convert--python-truthy-p xlmroberta-p)
            'xlmroberta-set-vocab 'parent-set-vocab)))

(defun nl-llm-convert-neobert-gguf-operations (hparams)
  "Return b13726 NeoBert.set_gguf_parameters writer operations."
  (let ((intermediate (gethash "intermediate_size" hparams))
        (norm-eps (gethash "norm_eps" hparams 1e-6)))
    (append (nl-llm-convert-bert-gguf-operations nil nil)
            (list (list 'add_feed_forward_length (truncate (/ (* 2 intermediate) 3.0)))
                  (list 'add_rope_freq_base 10000.0)
                  (list 'add_rope_scaling_type "NONE")
                  (list 'add_layer_norm_rms_eps norm-eps)
                  (list 'add_pooling_type "CLS")))))

(defun nl-llm-convert-neobert-filter-tensor-name (name)
  "Apply b13726 NeoBert.filter_tensors to NAME.
Drop decoder tensors, strip a leading `model.' wrapper, and pass remaining
names through the inherited BERT and TextModel filters."
  (unless (string-prefix-p "decoder." name)
    (when (string-prefix-p "model." name)
      (setq name (substring name 6)))
    (nl-llm-convert-bert-filter-tensor-name
     name #'nl-llm-convert-filter-text-tensor-name)))

(defun nl-llm-convert-eurobert-vocab-operations ()
  "Return b13726 EuroBertModel.set_vocab writer operations."
  (list (list 'add_add_bos_token :false) (list 'set_vocab_gpt2)))

(defun nl-llm-convert-eurobert-gguf-operations (pooling-operations)
  "Return EuroBertModel metadata after parent and pooling calls."
  (append (list (list 'add_causal_attention :false)
                (list 'add_rope_scaling_type "NONE"))
          pooling-operations))

(defun nl-llm-convert-eurobert-filter-tensor-name (name)
  "Apply b13726 EuroBertModel.filter_tensors through TextModel filtering."
  (when (string-prefix-p "model." name)
    (setq name (substring name 6)))
  (nl-llm-convert-filter-text-tensor-name name))

(defun nl-llm-convert-xlmr-filter-tensor-name (name)
  "Apply b13726 XLMRobertaModel.filter_tensors to NAME."
  (when (string-prefix-p "roberta." name)
    (setq name (substring name 8)))
  (setq name (replace-regexp-in-string (regexp-quote ".parametrizations.")
                                       "." name t t))
  (when (string-suffix-p ".original" name)
    (setq name (substring name 0 -9)))
  (nl-llm-convert-bert-filter-tensor-name
   name #'nl-llm-convert-filter-text-tensor-name))

(defun nl-llm-convert-xlmr-vocab-dispatch ()
  "Return the b13726 XLMRobertaModel.set_vocab delegated operation."
  (list 'xlmroberta-set-vocab))

(defun nl-llm-convert-xlmr-set-type-operations (lora-names)
  "Return b13726 XLMRobertaModel.set_type calls for LORA-NAMES.
Each adapter receives its adapter type metadata before the inherited model
writer receives the base model type."
  (append
   (apply #'append
          (mapcar (lambda (name)
                    (list (list name 'add_type "adapter")
                          (list name 'add_string "adapter.type" "lora")))
                  lora-names))
   (list (list "model" 'add_type "model"))))

(defun nl-llm-convert-xlmr-write-operations (lora-names)
  "Return b13726 XLMRobertaModel.write call order for LORA-NAMES."
  (append
   (list (list "model" 'parent-write))
   (apply #'append
          (mapcar (lambda (name)
                    (list (list name 'write_header_to_file)
                          (list name 'write_kv_data_to_file)
                          (list name 'write_tensors_to_file t)
                          (list name 'close)))
                  lora-names))))

(defun nl-llm-convert-xlmr-lora-parameter-operations
    (lora-names lora-alpha task-instructions)
  "Return b13726 XLMRobertaModel.set_gguf_parameters LoRA writer calls.
TASK-INSTRUCTIONS is a hash table or association list keyed by adapter name."
  (when (nl-llm-convert--python-truthy-p task-instructions)
    (unless (and lora-names
                 (cl-every (lambda (name)
                             (if (hash-table-p task-instructions)
                                 (not (eq (gethash name task-instructions :missing)
                                          :missing))
                               (assoc name task-instructions)))
                           lora-names))
      (error "AssertionError")))
  (apply #'append
         (mapcar
          (lambda (name)
            (append
             (list (list name 'add_float32 "adapter.lora.alpha"
                         (if (or (eq lora-alpha :missing) (eq lora-alpha :null))
                             1.0 lora-alpha))
                   (list name 'add_string "adapter.lora.task_name" name))
             (when (nl-llm-convert--python-truthy-p task-instructions)
               (list (list name 'add_string "adapter.lora.prompt_prefix"
                           (if (hash-table-p task-instructions)
                               (gethash name task-instructions)
                             (cdr (assoc name task-instructions))))))))
          lora-names)))

(defun nl-llm-convert-xlmr-init-state (provided-hparams loaded-hparams)
  "Return XLMRobertaModel.__init__ state from provided or loaded hparams.
PROVIDED-HPARAMS is :null when omitted or explicitly None; LOADED-HPARAMS is
the value returned by ModelBase.load_hparams in that branch."
  (let* ((load-p (eq provided-hparams :null))
         (hparams (if load-p loaded-hparams provided-hparams))
         (lora-names (gethash "lora_adaptations" hparams))
         (lora-p (nl-llm-convert--python-truthy-p lora-names)))
    (list hparams
          (if lora-p "JINA_BERT_V3" "BERT")
          (if lora-p lora-names nil)
          load-p
          '("tokenizer-init"))))

(defun nl-llm-convert-xlmr-extra-writer-configs
    (fname-out lora-names model-arch-name arch-names endianess use-temp-file dry-run)
  "Return XLMRobertaModel.generate_extra_tensors adapter writer configs.
ARCH-NAMES maps model architecture identifiers to GGUF architecture strings."
  (when lora-names
    (let ((architecture (if (hash-table-p arch-names)
                            (gethash model-arch-name arch-names)
                          (cdr (assoc model-arch-name arch-names)))))
      (mapcar (lambda (name)
                (list name
                      (nl-llm-convert-add-prefix-to-filename
                       fname-out (concat "lora-" name "-"))
                      architecture endianess use-temp-file dry-run))
              lora-names))))

(defun nl-llm-convert-xlmr-modify-tensor-step
    (name data block-id position-offset lora-names map-tensor-name add-lora-tensor
          parent-transform)
  "Apply b13726 XLMRobertaModel.modify_tensors to nested array DATA.
MAP-TENSOR-NAME maps base tensor names; ADD-LORA-TENSOR receives adapter
name, mapped name, 2-D values, and the raw dtype label.  PARENT-TRANSFORM
handles ordinary tensors after position slicing."
  (when (and (equal name "embeddings.position_embeddings.weight")
             (not (or (null position-offset) (eq position-offset :null))))
    (unless (integerp position-offset)
      (error "slice indices must be integers or None or have an __index__ method"))
    (let* ((length (length data))
           (start (if (< position-offset 0)
                      (max 0 (+ length position-offset))
                    (min position-offset length))))
      (setq data (nthcdr start data))))
  (if (or (string-suffix-p ".0.lora_A" name)
          (string-suffix-p ".0.lora_B" name))
      (unless (string-prefix-p "pooler.dense" name)
        (unless (= (length data) (length lora-names))
          (error "AssertionError"))
        (let ((base-name (substring name 0 -9))
              (suffix (downcase (substring name -7))))
          (dotimes (index (length lora-names))
            (let* ((lora-name (nth index lora-names))
                   (new-name (concat (funcall map-tensor-name base-name) suffix))
                   (matrix (nth index data)))
              (when (equal new-name "token_embd.weight.lora_b")
                (setq matrix
                      (if (vectorp matrix)
                          (apply #'cl-mapcar #'vector (append matrix nil))
                        (apply #'cl-mapcar #'list matrix))))
              (when (string-prefix-p "token_types.weight." new-name)
                (setq new-name
                      (concat (substring new-name 0 -1)
                              (if (string-suffix-p "b" new-name) "a" "b"))))
              (funcall add-lora-tensor lora-name new-name matrix "F32")))))
    (funcall parent-transform name data block-id)))

(defun nl-llm-convert-jina-bert-v2-vocab-dispatch (tokenizer-class
                                                  tokenizer-json-present
                                                  pre-tokenizer-type)
  "Return b13726 JinaBertV2Model.set_vocab operations for tokenizer inputs."
  (when (eq tokenizer-class :missing)
    (signal 'error (list (concat (string 39) "tokenizer_class" (string 39)))))
  (cond ((equal tokenizer-class "BertTokenizer")
         (list (list 'parent-set-vocab)))
        ((equal tokenizer-class "RobertaTokenizer")
         (list (list (if (and (nl-llm-convert--python-truthy-p tokenizer-json-present)
                             (equal pre-tokenizer-type "Whitespace"))
                        'set-vocab-whitespace 'set-vocab-gpt2))
               (list 'add-token-type-count 2)))
        (t (signal 'error
                   (list (format "Tokenizer %s is not supported for JinaBertModel"
                                 (if (eq tokenizer-class :null) "None"
                                   tokenizer-class)))))))

(defun nl-llm-convert-modernbert-vocab-operations ()
  "Return b13726 ModernBertModel.set_vocab writer operations."
  (list (list 'add_add_bos_token t)
        (list 'add_add_eos_token t)
        (list 'add_add_sep_token t)
        (list 'set_vocab_gpt2)))

(defun nl-llm-convert-modernbert-filter-tensor-name (name)
  "Apply b13726 ModernBertModel.filter_tensors to NAME."
  (when (string-prefix-p "model." name)
    (setq name (substring name 6)))
  (nl-llm-convert-bert-filter-tensor-name
   name #'nl-llm-convert-filter-text-tensor-name))

(defun nl-llm-convert-modernbert-vocab-base (tokens token-types pre-tokenizer)
  "Apply b13726 ModernBertModel.get_vocab_base to assembled vocabulary data."
  (let ((tokens (copy-sequence tokens))
        (token-types (copy-sequence token-types)))
    (when (equal pre-tokenizer "mmbert")
      (dotimes (index (length tokens))
        (let ((token (nth index tokens)))
          (when (and (equal (nth index token-types) 4)
                     (stringp token) (> (length token) 0)
                     (string-match-p "\\` *\\'" token))
            (setcar (nthcdr index tokens) (make-string (length token) ?▁))
            (setcar (nthcdr index token-types) 1)))))
    (list tokens token-types pre-tokenizer)))

(defun nl-llm-convert-modernbert-gguf-operations (hparams)
  "Return b13726 ModernBertModel.set_gguf_parameters writer operations.
HPARAMS is the model configuration; inherited BERT operations are handled by
the parent converter."
  (let ((pattern (gethash "global_attn_every_n_layers" hparams :missing))
        (hidden-act (gethash "hidden_activation" hparams :missing)))
    (append
     (list (list 'add_sliding_window (gethash "local_attention" hparams)))
     (unless (or (eq pattern :missing) (eq pattern :null))
       (list (list 'add_sliding_window_pattern pattern)))
     (list (list 'add_rope_scaling_type "NONE")
           (list 'add_vocab_size (gethash "vocab_size" hparams)))
     (when (and (not (eq hidden-act :missing))
                (nl-llm-convert--python-truthy-p hidden-act))
       (list (list 'add_hidden_act hidden-act))))))

(defun nl-llm-convert-modernbert-modify-tensor-step (name data block-id labels
                                                         parent-transform)
  "Apply b13726 ModernBertModel.modify_tensors and BertModel delegation.
LABELS selects the classifier weight/bias name rewrite; PARENT-TRANSFORM is
called with the rewritten name, unchanged DATA, and BLOCK-ID."
  (nl-llm-convert-bert-modify-tensor-step
   name data block-id labels parent-transform))

(defun nl-llm-convert-modernbert-decision-gguf-operations (hparams)
  "Return b13726 ModernBertDecisionModel GGUF writer operations.
Model the method's direct decision-head metadata calls from HPARAMS; the
inherited ModernBERT operations are provided by the parent converter."
  (let* ((decision (gethash "decision" hparams))
         (temperatures (gethash "temperature" decision nil))
         (by-options (gethash "temperature_by_options" decision nil))
         (operations (list (list 'add_decision_type "laya")
                           (list 'add_decision_block_count
                                 (gethash "head_layers" decision))
                           (list 'add_decision_max_head_tokens
                                 (gethash "head_max_len" decision 256))))
         (option-operations nil))
    (dolist (name '("choice" "score" "noul"))
      (when temperatures
        (setq operations
              (append operations
                      (list (list 'add_decision_temperature name
                                  (pop temperatures)))))))
    (when (hash-table-p by-options)
      (maphash
       (lambda (name value)
         (push (list 'add_decision_temperature
                     (string-trim-right
                      (replace-regexp-in-string
                       "-" "_" (replace-regexp-in-string ":" "." name t t) t t)
                      "+")
                     value)
               option-operations))
       by-options))
    (when (listp by-options)
      (dolist (entry by-options)
        (push (list 'add_decision_temperature
                    (string-trim-right
                     (replace-regexp-in-string
                      "-" "_" (replace-regexp-in-string ":" "." (car entry) t t) t t)
                     "+")
                    (cdr entry))
              option-operations)))
    (append operations (nreverse option-operations))))

(defun nl-llm-convert-modernbert-decision-filter-tensor-name (name)
  "Apply b13726 ModernBertDecisionModel.filter_tensors to NAME."
  (unless (or (string-prefix-p "act_head." name) (equal name "temperature"))
    (when (string-prefix-p "encoder." name)
      (setq name (substring name 8)))
    (nl-llm-convert-modernbert-filter-tensor-name name)))

(defun nl-llm-convert-modernbert-decision-modify-tensor-step
    (name data block-id block-count head-layers parent-transform)
  "Apply b13726 ModernBertDecisionModel.modify_tensors to one tensor.
Renumber decision head blocks after the encoder, rewrite `in_proj_', then
delegate NAME, DATA, and BLOCK-ID to PARENT-TRANSFORM."
  (when (and (string-prefix-p "head.layers." name)
             (not (or (null block-id) (eq block-id :null))))
    (let ((parts (split-string name "\\." nil)))
      (when (< (length parts) 4)
        (error "list index out of range"))
      (unless (and (numberp block-id) (numberp block-count) (numberp head-layers))
        (error "unsupported block index arithmetic"))
      (setq name (format "head.layers.%s.%s"
                         (+ block-id (- block-count head-layers))
                         (replace-regexp-in-string
                          "in_proj_" "in_proj."
                          (string-join (nthcdr 3 parts) ".") t t)))))
  (funcall parent-transform name data block-id))

(defun nl-llm-convert-modernbert-decision-hparams (encoder-hparams decision)
  "Apply b13726 `_load_decision_hparams' to ENCODER-HPARAMS and DECISION.
Append decision head blocks and replace the scalar intermediate width with
the per-layer widths used by the encoder and decision head."
  (let* ((hparams (copy-hash-table encoder-hparams))
         (layers (gethash "num_hidden_layers" hparams))
         (head-layers (gethash "head_layers" decision))
         (width (gethash "intermediate_size" hparams))
         (head-width (* 4 (gethash "hidden_size" hparams))))
    (puthash "architectures" '("ModernBertDecisionModel") hparams)
    (puthash "decision" decision hparams)
    (puthash "num_hidden_layers" (+ layers head-layers) hparams)
    (puthash "intermediate_size"
             (append (make-list (max 0 layers) width)
                     (make-list (max 0 head-layers) head-width))
             hparams)
    hparams))

(defun nl-llm-convert-modernbert-decision-checkpoint-p (directory)
  "Return whether DIRECTORY matches b13726's ModernBERT decision checkpoint.
The encoder config and at least one decision config must be regular files."
  (and (file-regular-p (expand-file-name "encoder/config.json" directory))
       (or (file-regular-p (expand-file-name "rl_agent_config.json" directory))
           (file-regular-p (expand-file-name "julia_config.json" directory)))))

(defun nl-llm-convert-modernbert-decision-template (class-token separator-token
                                                              mask-token julia-p)
  "Return b13726 ModernBertDecisionModel's `systemone' Jinja template.
CLASS-TOKEN, SEPARATOR-TOKEN, and MASK-TOKEN come from tokenizer config;
JULIA-P selects the Julia decision option rendering branch."
  (let* ((description "{{ o.description if o.description is string else o.description | tojson }}")
         (instructions "{{ instructions if instructions is string else instructions | tojson }}")
         (state "{{ state if state is string else state | tojson }}")
         (option
          (if julia-p
              (concat "{% if o.description %}" description
                      "{% else %}{{ o.key }}{% endif %}")
            (concat "{% if type == 'choice' %}{{ o.key }}{% if o.description %}: "
                    description "{% endif %}"
                    "{% elif type == 'score' %}level {{ o.key }}: " description
                    "{% else %}{{ o.key }}: {% if o.description %}" description
                    "{% elif o.key == 'true' %}yes, the statement holds"
                    "{% else %}no, the statement does not hold{% endif %}{% endif %}"))))
    (concat class-token "{{ type }} question: " instructions separator-token
            "{% for o in options %}" mask-token " " option "{% endfor %}"
            separator-token state separator-token)))

(defun nl-llm-convert-modernbert-decision-vocab-operations (tokenizer-config
                                                             architecture)
  "Return b13726 ModernBertDecisionModel.set_vocab writer operations.
TOKENIZER-CONFIG supplies its class, separator, and mask token values;
ARCHITECTURE selects the Julia or Laya template branch."
  (let ((template (make-hash-table :test 'equal)))
    (puthash "name" "systemone" template)
    (puthash "template"
             (nl-llm-convert-modernbert-decision-template
              (gethash "cls_token" tokenizer-config)
              (gethash "sep_token" tokenizer-config)
              (gethash "mask_token" tokenizer-config)
              (equal architecture "JuliaDecisionModel"))
             template)
    (append (nl-llm-convert-modernbert-vocab-operations)
            (list (list 'add_token_type_count 3)
                  (list 'add_chat_template (list template))))))

(defun nl-llm-convert-nomicbert-modify-tensor-step (name data shape hparams block-id
                                                        parent-transform)
  "Apply b13726 NomicBertModel expert tensor view and transpose.
DATA is a flat sequence and SHAPE describes its current dimensions.  The
callback receives the final NAME, flat DATA, SHAPE, and BLOCK-ID."
  (let ((inner (gethash "n_inner" hparams))
        (embedding (gethash "n_embd" hparams)))
    (when (string-match-p (regexp-quote "mlp.experts.mlp.w1") name)
      (let* ((n-experts (nl-llm-convert-find-hparam
                        hparams '("num_local_experts" "num_experts")))
             (expected (* n-experts inner embedding)))
        (unless (= (length data) expected)
          (error "shape mismatch: NomicBERT expert tensor has %d values, expected %d"
                 (length data) expected))
        (setq shape (list n-experts inner embedding)
              name (concat name ".weight"))))
    (when (string-match-p (regexp-quote "mlp.experts.mlp.w2") name)
      (let* ((n-experts (nl-llm-convert-find-hparam
                        hparams '("num_local_experts" "num_experts")))
             (values (vconcat data))
             (expected (* n-experts inner embedding))
             (reordered nil))
        (unless (= (length values) expected)
          (error "shape mismatch: NomicBERT expert tensor has %d values, expected %d"
                 (length values) expected))
        (dotimes (expert n-experts)
          (dotimes (emb embedding)
            (dotimes (row inner)
              (push (aref values (+ (* expert inner embedding)
                                    (* row embedding) emb)) reordered))))
        (setq data (nreverse reordered)
              shape (list n-experts embedding inner)
              name (concat name ".weight"))))
    (funcall parent-transform name data shape block-id)))

(defun nl-llm-convert-nomicbert-init (hparams tokenizer-xlmr-p)
  "Apply b13726 NomicBertModel.__init__ checks to HPARAMS.
TOKENIZER-XLMR-P controls the inherited XLM-RoBERTa position adjustment.
Return a plist with the normalized model architecture, position offset, and
mutated hparams."
  (let* ((is-moe (nl-llm-convert--python-truthy-p
                  (gethash "moe_every_n_layers" hparams)))
         (architecture (if is-moe "NOMIC_BERT_MOE" "NOMIC_BERT"))
         (position-offset (when (nl-llm-convert--python-truthy-p tokenizer-xlmr-p)
                            (nl-llm-convert-bert-xlmr-tokenizer-init hparams)))
         (positions (gethash "n_positions" hparams :missing))
         (trained (gethash "max_trained_positions" hparams 2048)))
    (when (eq positions :missing)
      (signal 'error (list (concat (string 39) "n_positions" (string 39)))))
    (cond ((and (equal positions 8192) (equal trained 2048))
           (puthash "n_positions" 2048 hparams))
          ((and (equal positions 2048) (equal trained 2048))
           (puthash "n_positions" 512 hparams))
          (t (signal 'error
                     (list (format "unrecognized parameters: n_positions=%s, max_trained_positions=%s"
                                   positions trained)))))
    (unless (equal (gethash "activation_function" hparams)
                   (if is-moe "gelu" "swiglu"))
      (signal 'error (list "")))
    (unless (eq (gethash "causal" hparams) :false)
      (signal 'error (list "")))
    (dolist (key '("qkv_proj_bias" "mlp_fc1_bias" "mlp_fc2_bias"))
      (unless (eq (gethash key hparams) (if is-moe t :false))
        (signal 'error (list ""))))
    (unless (eq (gethash "prenorm" hparams) :false)
      (signal 'error (list "")))
    (unless (and (numberp (gethash "rotary_emb_fraction" hparams))
                 (= (gethash "rotary_emb_fraction" hparams) 1.0))
      (signal 'error (list "")))
    (unless (eq (gethash "rotary_emb_interleaved" hparams) :false)
      (signal 'error (list "")))
    (unless (or (null (gethash "rotary_emb_scale_base" hparams))
                (eq (gethash "rotary_emb_scale_base" hparams) :null))
      (signal 'error (list "")))
    (list :is-moe (if is-moe t :false)
          :architecture architecture
          :position-offset position-offset
          :hparams hparams)))

(defun nl-llm-convert-distilbert-gguf-operations ()
  "Return b13726 DistilBertModel.set_gguf_parameters writer operations."
  (cons (list 'add_layer_norm_eps 1e-12)
        (nl-llm-convert-bert-gguf-operations nil nil)))

(cl-defun nl-llm-convert-roberta-vocab-operations (tokenizer-json-present
                                                    &optional (type-vocab-size nil
                                                               type-vocab-size-p))
  "Return b13726 RobertaModel.set_vocab branch operations.
TOKENIZER-JSON-PRESENT selects the GPT-2 tokenizer path.  TYPE-VOCAB-SIZE is
passed through exactly when explicitly supplied; otherwise the method uses 1."
  (if (nl-llm-convert--python-truthy-p tokenizer-json-present)
      (list (list 'set_vocab_gpt2)
            (list 'add_token_type_count
                  (if type-vocab-size-p type-vocab-size 1)))
    (list (list 'parent_set_vocab))))

(defun nl-llm-convert-roberta-modify-tensor-step (name tensor position-offset
                                                      parent-transform)
  "Apply b13726 RobertaModel.modify_tensors to one NAME and TENSOR.
Slice position embeddings by POSITION-OFFSET when it is set, then pass the
result through PARENT-TRANSFORM as the inherited BertModel method does."
  (when (and (equal name "embeddings.position_embeddings.weight")
             (not (or (null position-offset) (eq position-offset :null))))
    (unless (integerp position-offset)
      (error "RobertaModel position offset must be an integer"))
    (let* ((length (length tensor))
           (start (if (< position-offset 0)
                      (max 0 (+ length position-offset))
                    (min position-offset length))))
      (setq tensor (nthcdr start tensor))))
  (funcall parent-transform name tensor nil))

(defun nl-llm-convert-bert-modify-tensor-step (name data block-id labels
                                                    parent-transform)
  "Apply BertModel.modify_tensors' classifier rename and parent delegation.
When LABELS is truthy, rewrite direct classifier weight/bias names.  Then call
PARENT-TRANSFORM with the resulting name, DATA, and BLOCK-ID."
  (when (nl-llm-convert--python-truthy-p labels)
    (cond ((equal name "classifier.weight")
           (setq name "classifier.out_proj.weight"))
          ((equal name "classifier.bias")
           (setq name "classifier.out_proj.bias"))))
  (funcall parent-transform name data block-id))

(defun nl-llm-convert-bert-extra-dense-tensor (dense-modules-p bert-architecture-p
                                                             dense-directory-p config weight)
  "Apply b13726 BertModel.generate_extra_tensors dense-head branch.
Return writer operations and the generated tensor pair, or nil when the
branch is not selected. WEIGHT is supplied by the safetensors reader."
  (when (and (nl-llm-convert--python-truthy-p dense-modules-p)
             bert-architecture-p
             (nl-llm-convert--python-truthy-p dense-directory-p))
    (unless (and (eq (gethash "bias" config :missing) :false)
                 (member (gethash "activation_function" config)
                         '("torch.nn.Identity"
                           "torch.nn.modules.linear.Identity")))
      (error "BERT dense export requires a bias-free projection with identity activation"))
    (list (list (list 'add_embedding_length_out (gethash "out_features" config)))
          (list (list "dense_2" weight)))))

(defun nl-llm-convert-bienenelfe1-init-hparams (hparams)
  "Apply b13726 Bienenelfe1Model.__init__ hparam aliases to HPARAMS."
  (puthash "num_shared_experts" 1 hparams)
  (puthash "route_norm" (gethash "norm_topk_prob" hparams) hparams)
  (puthash "intermediate_size" (gethash "moe_intermediate_size" hparams) hparams)
  hparams)

(defun nl-llm-convert-bienenelfe1-gguf-operations (hparams)
  "Return b13726 Bienenelfe1Model.set_gguf_parameters writer calls."
  (list (list 'add_expert_shared_feed_forward_length
              (gethash "shared_expert_intermediate_size" hparams))
        (list 'add_sliding_window_pattern
              (mapcar (lambda (type)
                        (if (equal type "sliding_attention") t :false))
                      (gethash "layer_types" hparams)))
        (list 'add_expert_gating_func "SIGMOID")))

(defun nl-llm-convert-bitnet-operations ()
  "Return BitnetModel-specific b13726 vocabulary and GGUF writer calls.
The inherited TextModel GGUF calls are emitted by the common writer."
  (list (list 'set_vocab_sentencepiece)
        (list 'add_rope_scaling_type "LINEAR")
        (list 'add_rope_scaling_factor 1.0)))

(defun nl-llm-convert--round-to-even (number)
  "Return NUMBER rounded to an integer using Python/Torch ties-to-even." 
  (let* ((lower (floor number))
         (fraction (- number lower)))
    (cond ((< fraction 0.5) lower)
          ((> fraction 0.5) (1+ lower))
          ((zerop (% lower 2)) lower)
          (t (1+ lower)))))

(defun nl-llm-convert--float32 (number)
  "Round NUMBER to the nearest finite IEEE-754 binary32 value.
The BitNet weight path explicitly converts values and each arithmetic
intermediate to torch.float32 before quantizing."
  (if (or (zerop number) (not (numberp number)))
      number
    (let* ((negative (< number 0))
           (absolute (abs number))
           (exponent (floor (/ (log absolute) (log 2.0))))
           ;; Correct possible one-unit errors from logarithm rounding.
           (exponent (if (< absolute (expt 2.0 exponent)) (1- exponent) exponent))
           (exponent (if (>= absolute (expt 2.0 (1+ exponent))) (1+ exponent) exponent))
           (step (expt 2.0 (- exponent 23)))
           (significand (nl-llm-convert--round-to-even (/ absolute step)))
           (rounded (* significand step)))
      (if negative (- rounded) rounded))))

(defun nl-llm-convert-bitnet-weight-quant (weight)
  "Apply b13726 BitnetModel.weight_quant to a nested-list WEIGHT.
WEIGHT must contain finite numeric values and represent a nonempty tensor.
Return the same nested-list shape with float32 ternary values scaled by the
mean absolute input value, clamped to a minimum scale of 1e-5."
  (let ((flat nil))
    (cl-labels ((collect (value)
                  (if (listp value)
                      (mapc #'collect value)
                    (unless (numberp value)
                      (error "BitNet tensor element is not numeric: %S" value))
                    (push (nl-llm-convert--float32 value) flat)))
                (transform (value inverse)
                  (if (listp value)
                      (mapcar (lambda (child) (transform child inverse)) value)
                    (let* ((scaled (nl-llm-convert--float32
                                    (* (nl-llm-convert--float32 value) inverse)))
                           (ternary (max -1 (min 1 (nl-llm-convert--round-to-even scaled)))))
                      (nl-llm-convert--float32 (/ ternary inverse))))))
      (collect weight)
      (unless flat (error "BitNet weight tensor must not be empty"))
      (let ((sum 0.0)
            (count (length flat)))
        (dolist (value (nreverse flat))
          (setq sum (nl-llm-convert--float32
                     (+ sum (nl-llm-convert--float32 (abs value))))))
        (let* ((scale (nl-llm-convert--float32
                       (max 1e-5 (nl-llm-convert--float32 (/ sum count)))))
               (inverse (nl-llm-convert--float32 (/ 1.0 scale))))
          (transform weight inverse))))))

(defun nl-llm-convert-bitnet-should-quantize-p (mapped-name block-id)
  "Return whether BitnetModel.modify_tensors quantizes MAPPED-NAME.
Match the seven b13726 projection tensor kinds with BLOCK-ID and the
canonical GGUF weight suffix."
  (let ((types '("ATTN_Q" "ATTN_K" "ATTN_V" "ATTN_OUT"
                 "FFN_UP" "FFN_DOWN" "FFN_GATE")))
    (cl-some
     (lambda (type)
       (let ((template (cdr (assoc-string type nl-llm-convert--tensor-names))))
         (when template
           (let ((name (if (string-match-p "{bid}" template)
                           (and (integerp block-id)
                                (nl-llm-convert--format-tensor-template template block-id))
                         (and (null block-id) template))))
             (and name (equal mapped-name (concat name ".weight")))))))
     types)))

(defun nl-llm-convert-bloom-gguf-operations (hparams block-count file-type)
  "Return b13726 BloomModel.set_gguf_parameters writer calls.
Resolve hidden size and head count aliases with the same primary-key
precedence as Bloom's Python dictionary lookups."
  (let* ((missing (make-symbol "missing"))
         (n-embed (gethash "hidden_size" hparams
                           (gethash "n_embed" hparams missing)))
         (n-head (gethash "n_head" hparams
                          (gethash "num_attention_heads" hparams missing))))
    (when (or (eq n-head missing) (eq n-embed missing)
              (eq n-head :null) (eq n-embed :null))
      (error "AssertionError"))
    (let ((epsilon (gethash "layer_norm_epsilon" hparams missing)))
      (when (eq epsilon missing)
        (error "KeyError: 'layer_norm_epsilon'"))
      (list (list 'add_context_length (gethash "seq_length" hparams n-embed))
            (list 'add_embedding_length n-embed)
            (list 'add_feed_forward_length (* 4 n-embed))
            (list 'add_block_count block-count)
            (list 'add_head_count n-head)
            (list 'add_head_count_kv n-head)
            (list 'add_layer_norm_eps epsilon)
            (list 'add_file_type file-type)))))

(defun nl-llm-convert--flatten-list (value)
  "Flatten nested list VALUE in row-major order."
  (if (listp value)
      (apply #'append (mapcar #'nl-llm-convert--flatten-list value))
    (list value)))

(defun nl-llm-convert--reshape-list (flat dimensions)
  "Reshape row-major FLAT values to nested list DIMENSIONS."
  (if (= (length dimensions) 1)
      (cl-subseq flat 0 (car dimensions))
    (let* ((width (apply #'* (cdr dimensions)))
           (result nil))
      (dotimes (index (car dimensions))
        (push (nl-llm-convert--reshape-list
               (cl-subseq flat (* index width) (* (1+ index) width))
               (cdr dimensions)) result))
      (nreverse result))))

(defun nl-llm-convert-bloom-modify-tensor-step (name data n-head n-embed)
  "Apply b13726 BloomModel.modify_tensors to NAME and nested-list DATA.
N-HEAD and N-EMBED must resolve from the model hparams. Reorder Bloom QKV
weight and bias tensors into the contiguous query, key, and value layout."
  (when (or (null n-head) (null n-embed))
    (error "AssertionError"))
  (let ((name (replace-regexp-in-string "transformer\\." "" name t t)))
    (cond
     ((string-match-p "\\`h\\.[0-9]+\\.self_attention\\.query_key_value\\.weight" name)
      (let* ((heads n-head)
             (embed n-embed)
             (head-dim (/ embed heads))
             (flat (nl-llm-convert--flatten-list data))
             (group nil))
        (dotimes (qkv 3)
          (dotimes (head heads)
            (dotimes (dim head-dim)
              (dotimes (column embed)
                (push (nth (+ (* (+ (* head 3) qkv) head-dim embed)
                              (* dim embed) column)
                           flat)
                      group)))))
        (cons name (nl-llm-convert--reshape-list
                    (nreverse group) (list (* 3 heads head-dim) embed)))))
     ((string-match-p "\\`h\\.[0-9]+\\.self_attention\\.query_key_value\\.bias" name)
      (let* ((heads n-head)
             (embed n-embed)
             (head-dim (/ embed heads))
             (flat (nl-llm-convert--flatten-list data))
             (group nil))
        (dotimes (qkv 3)
          (dotimes (head heads)
            (dotimes (dim head-dim)
              (push (nth (+ (* head 3 head-dim) (* qkv head-dim) dim) flat) group))))
        (cons name (nreverse group))))
     (t (cons name data)))))

(defun nl-llm-convert--nested-shape (value)
  "Return the shape of rectangular nested-list VALUE."
  (if (listp value)
      (if value
          (cons (length value) (nl-llm-convert--nested-shape (car value)))
        '(0))
    nil))

(defun nl-llm-convert--slice-first-axis (value start end)
  "Return VALUE's first-axis slice from START to END."
  (cl-subseq value start end))

(defun nl-llm-convert-baichuan-reverse-hf-permute (weights n-head &optional n-kv-head)
  "Apply b13726 BaichuanModel._reverse_hf_permute to nested-list WEIGHTS."
  (when (and n-kv-head (/= n-head n-kv-head))
    (setq n-head (/ n-head n-kv-head)))
  (let* ((shape (nl-llm-convert--nested-shape weights))
         (rows (car shape))
         (tail-shape (cdr shape))
         (tail-count (if tail-shape (apply #'* tail-shape) 1))
         (rows-per-head (/ rows n-head 2))
         (flat (nl-llm-convert--flatten-list weights))
         (result nil))
    (dotimes (head n-head)
      (dotimes (row rows-per-head)
        (dotimes (part 2)
          (let ((offset (* (+ (* (+ (* head 2) part) rows-per-head) row)
                           tail-count)))
            (dotimes (index tail-count)
              (push (nth (+ offset index) flat) result))))))
    (nl-llm-convert--reshape-list (nreverse result) shape)))

(defun nl-llm-convert-baichuan-reverse-hf-permute-part
    (weights n-part n-head &optional n-head-kv)
  "Apply b13726 BaichuanModel._reverse_hf_permute_part to WEIGHTS."
  (let* ((rows (car (nl-llm-convert--nested-shape weights)))
         (width (/ rows 3)))
    (nl-llm-convert-baichuan-reverse-hf-permute
     (nl-llm-convert--slice-first-axis weights (* width n-part) (* width (1+ n-part)))
     n-head n-head-kv)))

(defun nl-llm-convert-baichuan-reverse-hf-part (weights n-part)
  "Apply b13726 BaichuanModel._reverse_hf_part to nested-list WEIGHTS."
  (let* ((rows (car (nl-llm-convert--nested-shape weights)))
         (width (/ rows 3)))
    (nl-llm-convert--slice-first-axis weights (* width n-part) (* width (1+ n-part)))))

(defun nl-llm-convert-baichuan-operations (hparams)
  "Return BaichuanModel vocabulary and subclass GGUF writer calls."
  (list (list 'set_vocab_sentencepiece)
        (list 'add_tensor_data_layout "Meta AI original pth")
        (list 'add_rope_dimension_count
              (/ (gethash "hidden_size" hparams)
                 (gethash "num_attention_heads" hparams)))))

(defun nl-llm-convert-baichuan-modify-pack (data name block-id hparams)
  "Apply b13726 BaichuanModel.modify_tensors to packed QKV DATA.
Return the mapped query, key, and value tensor pairs for W_pack. Other names
signal the recursion failure produced by the source method's self-delegation."
  (let ((heads (gethash "num_attention_heads" hparams))
        (heads-kv (gethash "num_key_value_heads" hparams
                           (gethash "num_attention_heads" hparams))))
    (if (and (integerp block-id)
             (equal name (format "model.layers.%d.self_attn.W_pack.weight" block-id)))
        (let ((q-name (nl-llm-convert--format-tensor-template
                       (cdr (assoc-string "ATTN_Q" nl-llm-convert--tensor-names)) block-id))
              (k-name (nl-llm-convert--format-tensor-template
              (cdr (assoc-string "ATTN_K" nl-llm-convert--tensor-names)) block-id))
              (v-name (nl-llm-convert--format-tensor-template
              (cdr (assoc-string "ATTN_V" nl-llm-convert--tensor-names)) block-id)))
          (setq q-name (concat q-name ".weight")
                k-name (concat k-name ".weight")
                v-name (concat v-name ".weight"))
          (list (cons q-name (nl-llm-convert-baichuan-reverse-hf-permute-part
                              data 0 heads heads))
                (cons k-name (nl-llm-convert-baichuan-reverse-hf-permute-part
                              data 1 heads heads-kv))
                (cons v-name (nl-llm-convert-baichuan-reverse-hf-part data 2))))
      (error "RecursionError: maximum recursion depth exceeded"))))

(defun nl-llm-convert-bailingmoe-gguf-operations (hparams)
  "Return b13726 BailingMoeModel.set_gguf_parameters writer calls."
  (let ((rope-dim (gethash "head_dim" hparams)))
    (when (or (null rope-dim) (eq rope-dim :null))
      (setq rope-dim (/ (gethash "hidden_size" hparams)
                        (gethash "num_attention_heads" hparams))))
    (list (list 'add_rope_dimension_count rope-dim)
          (list 'add_leading_dense_block_count (gethash "first_k_dense_replace" hparams))
          (list 'add_vocab_size (gethash "vocab_size" hparams))
          (list 'add_expert_feed_forward_length (gethash "moe_intermediate_size" hparams))
          (list 'add_expert_weights_scale 1.0)
          (list 'add_expert_shared_count (gethash "num_shared_experts" hparams))
          (list 'add_expert_weights_norm (gethash "norm_topk_prob" hparams)))))

(defun nl-llm-convert-bailingmoe-vocab-operations ()
  "Return the b13726 BailingMoeModel.set_vocab delegation."
  (list (list 'set_vocab_gpt2)))

(defun nl-llm-convert-bailingmoe-permute (weights n-head n-head-kv)
  "Apply b13726 BailingMoeModel.permute to nested-list WEIGHTS."
  (nl-llm-convert-baichuan-reverse-hf-permute
   weights (if (and n-head-kv (/= n-head n-head-kv)) n-head-kv n-head) nil))

(defun nl-llm-convert-bailingmoe3-is-full-attention-p (hparams block-id)
  "Return b13726 BailingMoeV3Model.is_full_attention for BLOCK-ID."
  (let ((layers (gethash "num_hidden_layers" hparams))
        (group-size (gethash "layer_group_size" hparams)))
    (or (>= block-id layers)
        (zerop (mod (1+ block-id) group-size))
        (>= block-id (* (/ layers group-size) group-size)))))

(defun nl-llm-convert-bailingmoe2-gguf-operations (hparams partial-rotary-factor)
  "Return b13726 BailingMoeV2Model.set_gguf_parameters writer calls."
  (let* ((rope-dim (gethash "head_dim" hparams))
         (shared-width (gethash "moe_shared_expert_intermediate_size" hparams
                                (* (gethash "moe_intermediate_size" hparams)
                                   (gethash "num_shared_experts" hparams))))
         (operations nil))
    (when (or (null rope-dim) (eq rope-dim :null))
      (setq rope-dim (/ (gethash "hidden_size" hparams)
                        (gethash "num_attention_heads" hparams))))
    (setq operations
          (list (list 'add_rope_dimension_count
                      (truncate (* rope-dim (if (eq partial-rotary-factor :missing)
                                                 0.5 partial-rotary-factor))))
                (list 'add_leading_dense_block_count (gethash "first_k_dense_replace" hparams))
                (list 'add_vocab_size (gethash "vocab_size" hparams))
                (list 'add_expert_feed_forward_length (gethash "moe_intermediate_size" hparams))
                (list 'add_expert_shared_feed_forward_length shared-width)
                (list 'add_expert_weights_scale (gethash "routed_scaling_factor" hparams))
                (list 'add_expert_shared_count (gethash "num_shared_experts" hparams))
                (list 'add_expert_weights_norm (gethash "norm_topk_prob" hparams))))
    (let ((nextn (gethash "num_nextn_predict_layers" hparams :missing)))
      (unless (eq nextn :missing)
        (setq operations (append operations (list (list 'add_nextn_predict_layers nextn)))))
      )
    operations))

(defun nl-llm-convert-bailingmoe3-gguf-operations (hparams block-count no-mtp)
  "Apply b13726 BailingMoeV3Model.set_gguf_parameters to HPARAMS.
Return subclass GGUF calls and mutate the model's `num_key_value_heads' to 1."
  (unless (nl-llm-convert--python-truthy-p (gethash "no_kda_lora" hparams))
    (error "ValueError: BailingMoeV3 KDA LoRA projections are not supported"))
  (unless (nl-llm-convert--python-truthy-p (gethash "kda_safe_gate" hparams))
    (error "ValueError: BailingMoeV3 non-safe KDA gates are not supported"))
  (unless (equal (gethash "gated_attention_proj_granularity_type" hparams) "head_wise")
    (error "ValueError: BailingMoeV3 requires head-wise attention gates"))
  (puthash "num_key_value_heads" 1 hparams)
  (let* ((kv-heads (cl-loop for block below block-count
                            collect (if (nl-llm-convert-bailingmoe3-is-full-attention-p
                                        hparams block) 1 0)))
         (operations (list (list 'add_head_count_kv kv-heads)
                           (list 'add_vocab_size (gethash "vocab_size" hparams))
                           (list 'add_ssm_conv_kernel (gethash "short_conv_kernel_size" hparams))
                           (list 'add_kda_head_dim (gethash "head_dim" hparams))
                           (list 'add_kda_safe_gate (gethash "kda_safe_gate" hparams))
                           (list 'add_kda_gate_lower_bound (gethash "kda_lower_bound" hparams))))
         (q-lora (gethash "q_lora_rank" hparams :missing)))
    (unless (eq q-lora :missing)
      (unless (eq q-lora :null)
        (setq operations (append operations (list (list 'add_q_lora_rank q-lora))))))
    (setq operations
          (append operations
                  (list (list 'add_kv_lora_rank (gethash "kv_lora_rank" hparams))
                        (list 'add_rope_dimension_count (gethash "qk_rope_head_dim" hparams))
                        (list 'add_key_length (+ (gethash "kv_lora_rank" hparams)
                                                 (gethash "qk_rope_head_dim" hparams)))
                        (list 'add_key_length_mla (+ (gethash "qk_nope_head_dim" hparams)
                                                     (gethash "qk_rope_head_dim" hparams)))
                        (list 'add_value_length_mla (gethash "v_head_dim" hparams))
                        (list 'add_expert_feed_forward_length (gethash "moe_intermediate_size" hparams))
                        (list 'add_expert_shared_feed_forward_length
                              (gethash "moe_shared_expert_intermediate_size" hparams))
                        (list 'add_expert_shared_count (gethash "num_shared_experts" hparams 1))
                        (list 'add_leading_dense_block_count (gethash "first_k_dense_replace" hparams))
                        (list 'add_expert_weights_scale (gethash "routed_scaling_factor" hparams))
                        (list 'add_expert_weights_norm (gethash "norm_topk_prob" hparams)))))
    (dolist (pair '(("expert_swiglu_limit_list" . add_swiglu_clamp_exp)
                    ("share_expert_swiglu_limit_list" . add_swiglu_clamp_shexp)))
      (let ((values (gethash (car pair) hparams :missing)))
        (unless (or (eq values :missing) (eq values :null))
          (let ((normalized
                 (mapcar (lambda (value)
                           (if (or (eq value :null) (null value)) 0.0
                             (if (numberp value) (float value)
                               (string-to-number value))))
                         (cl-subseq values 0 (min block-count (length values))))))
            (while (< (length normalized) block-count)
              (setq normalized (append normalized (list 0.0))))
            (setq operations (append operations (list (list (cdr pair) normalized))))))))
    (let ((nextn (gethash "num_nextn_predict_layers" hparams 0)))
      (when (and (not no-mtp) (nl-llm-convert--python-truthy-p nextn))
        (setq operations (append operations (list (list 'add_nextn_predict_layers nextn))))))
    operations))

(defun nl-llm-convert-bailingmoe3-filter-name (name main-layers no-mtp mtp-only)
  "Apply b13726 BailingMoeV3Model.filter_tensors local rules to NAME.
Return the rewritten name, or nil when the method drops the tensor."
  (when (string-suffix-p ".expert_bias" name)
    (setq name (concat name ".bias")))
  (if (null main-layers)
      name
    (let* ((layer (when (string-match "\\`model\\.layers\\.\\([0-9]+\\)\\." name)
                    (string-to-number (match-string 1 name))))
           (is-mtp (and layer (>= layer main-layers))))
      (cond ((and is-mtp (nl-llm-convert--python-truthy-p no-mtp)) nil)
            ((and (nl-llm-convert--python-truthy-p mtp-only)
                  (not is-mtp)
                  (not (member name '("model.word_embeddings.weight"
                                      "model.norm.weight" "lm_head.weight")))) nil)
            (t name)))))

(defun nl-llm-convert-bailingmoe3vl-gguf-operations (hparams)
  "Return b13726 BailingMoeV3VLModel's added rope-section writer call."
  (let ((sections (gethash "mrope_section" hparams :missing))
        (rope-dim (gethash "qk_rope_head_dim" hparams)))
    (when (or (eq sections :missing) (eq sections :null))
      (error "ValueError: BailingMoeV3VL requires mrope_section in the config"))
    (let* ((first-three (cl-subseq sections 0 (min 3 (length sections))))
           (sum (apply #'+ first-three)))
      (unless (= (* sum 2) rope-dim)
        (error "ValueError: mrope_section counts must sum to qk_rope_head_dim / 2"))
      (list (list 'add_rope_dimension_sections (append first-three '(0)))))))

(defun nl-llm-convert-bailingmoe3vl-vision-gguf-operations (vision-hparams global-config)
  "Return b13726 BailingMoeV3VLVisionModel metadata writer calls."
  (unless (hash-table-p vision-hparams)
    (error "AssertionError"))
  (let ((merge-size (gethash "spatial_merge_size" vision-hparams))
        (text-config (gethash "text_config" global-config)))
    (append (list (list 'add_clip_projector_type "ling3vl")
                  (list 'add_vision_use_gelu t))
            (unless (or (null merge-size) (eq merge-size :null))
              (list (list 'add_vision_spatial_merge_size (truncate merge-size))))
            (list (list 'add_vision_attention_layernorm_eps
                        (if (hash-table-p text-config)
                            (gethash "rms_norm_eps" text-config 1e-6)
                          1e-6))))))

(defun nl-llm-convert-bailingmoe3vl-vision-filter-name (name)
  "Apply b13726 BailingMoeV3VLVisionModel.filter_tensors to NAME."
  (cond
   ((string-prefix-p "lm_head." name) nil)
   ((string-prefix-p "linear_proj" name)
    (let ((parts (split-string name "\\.")))
      (unless (= (length parts) 3)
        (error "ValueError: Unexpected linear_proj tensor: %s" name))
      (unless (string-match-p "\\`[0-9]+\\'" (nth 1 parts))
        (error "ValueError: invalid literal for int() with base 10: '%s'" (nth 1 parts)))
      (format "mm.%d.%s" (string-to-number (nth 1 parts)) (nth 2 parts))))
   ((string-prefix-p "model.visual." name)
    (concat "visual." (substring name (length "model.visual."))))
   ((not (string-prefix-p "visual." name)) nil)
   (t name)))

(defun nl-llm-convert-bailingmoe3vl-vision-init (vision-hparams)
  "Apply b13726 BailingMoeV3VLVisionModel.__init__ config checks.
Return the configured `image_emb_dim' value or signal the source error."
  (when (or (null vision-hparams) (eq vision-hparams :null))
    (error "AssertionError"))
  (unless (eq (gethash "disable_merger_proj" vision-hparams) t)
    (error "ValueError: BailingMoeV3VL requires disable_merger_proj=true"))
  (let ((image-emb-dim (gethash "out_hidden_size" vision-hparams :null)))
    (when (or (null image-emb-dim) (eq image-emb-dim :null))
      (error "ValueError: BailingMoeV3VL vision config requires out_hidden_size"))
    image-emb-dim))

(defun nl-llm-convert-bailingmoe3vl-vision-modify (vision-hparams name data bid parent-transform)
  "Apply b13726 BailingMoeV3VLVisionModel.modify_tensors local branches.
Rename top-level projector and merger norm tensors; call PARENT-TRANSFORM
with DATA, NAME, and BID for all Qwen3VL parent cases."
  (unless (hash-table-p vision-hparams)
    (error "AssertionError"))
  (cond
   ((or (string-prefix-p "mm.0." name) (string-prefix-p "mm.2." name))
    (list (cons name data)))
   ((or (equal name "visual.merger.norm.weight")
        (equal name "visual.merger.norm.bias"))
    (list (cons (concat "mm.input_norm." (car (last (split-string name "\\.")))) data)))
   (t (funcall parent-transform data name bid))))

(defun nl-llm-convert-qwen3vl-vision-modify (name data bid deepstack-indices parent-transform)
  "Apply b13726 Qwen3VLVisionModel.modify_tensors local tensor rewrites.
Call PARENT-TRANSFORM with DATA, NAME, and BID for ordinary mapped tensors."
  (cond
   ((string-prefix-p "visual.deepstack_merger_list." name)
    (unless (string-match "\\`visual\\.deepstack_merger_list\\.\\([^.]+\\)\\.\\(.*\\)\\'" name)
      (error "ValueError: Unexpected deepstack tensor: %s" name))
    (let* ((prefix (match-string 1 name))
           (target (match-string 2 name)))
      (unless (string-match-p "\\`[0-9]+\\'" prefix)
        (error "ValueError: invalid literal for int() with base 10: '%s'" prefix))
      (let* ((index (string-to-number prefix))
             (layer (nth index deepstack-indices))
             (parts (cond ((string-prefix-p "norm." target)
                           (cons "V_DS_NORM" (substring target (length "norm."))))
                          ((string-prefix-p "linear_fc1." target)
                           (cons "V_DS_FC1" (substring target (length "linear_fc1."))))
                          ((string-prefix-p "linear_fc2." target)
                           (cons "V_DS_FC2" (substring target (length "linear_fc2."))))
                          (t (error "ValueError: Unexpected deepstack tensor: %s" name))))
             (mapped (concat (nl-llm-convert--format-tensor-template
                              (cdr (assoc-string (car parts) nl-llm-convert--tensor-names)) layer)
                             "." (cdr parts))))
        (funcall parent-transform data mapped bid))))
   ((string-prefix-p "visual.merger." name)
    (let ((suffix (if (string-match "\\`visual\\.merger\\.\\(.*\\)\\'" name)
                      (match-string 1 name) "")))
      (cond
       ((string-prefix-p "linear_fc" suffix)
        (unless (string-match "\\`linear_fc\\([^.]+\\)\\.\\(.*\\)\\'" suffix)
          (error "ValueError: Unexpected merger tensor: %s" name))
        (let ((fc-num (string-to-number (match-string 1 suffix)))
              (tail (match-string 2 suffix)))
          (unless (member (match-string 1 suffix) '("1" "2"))
            (error "ValueError: unexpected fc index %d in %s" fc-num name))
          (list (cons (concat (nl-llm-convert--format-tensor-template
                               (cdr (assoc-string "V_MMPROJ" nl-llm-convert--tensor-names))
                               (if (= fc-num 1) 0 2))
                              "." tail) data))))
       ((string-prefix-p "norm." suffix)
        (let ((tail (substring suffix (length "norm."))))
          (list (cons (concat (cdr (assoc-string "V_POST_NORM" nl-llm-convert--tensor-names))
                              "." tail) data))))
       (t (error "ValueError: Unexpected merger tensor: %s" name)))))
   ((equal name "visual.patch_embed.proj.weight")
    (let ((shape (nl-llm-convert--nested-shape data)))
      (unless (= (length shape) 5) (error "ValueError: too many values to unpack (expected 5)"))
      (unless (= (nth 2 shape) 2)
        (error "ValueError: Current implementation only supports temporal_patch_size of 2"))
      (let ((patch-name (cdr (assoc-string "V_ENC_EMBD_PATCH" nl-llm-convert--tensor-names))))
        (list (cons (concat patch-name ".weight")
                    (mapcar (lambda (channels)
                              (mapcar (lambda (kernel) (car kernel)) channels)) data))
              (cons (concat patch-name ".weight.1")
                    (mapcar (lambda (channels)
                              (mapcar (lambda (kernel) (cadr kernel)) channels)) data))))))
   ((equal name "visual.patch_embed.proj.bias")
    (list (cons (concat (cdr (assoc-string "V_ENC_EMBD_PATCH" nl-llm-convert--tensor-names))
                        ".bias") data)))
   (t (funcall parent-transform data name bid))))

(defun nl-llm-convert-mmproj-modify-step (data name tensor-map)
  "Apply b13726 ModelBase.modify_tensors default name mapping for MMPROJ.
Return the mapped name and unchanged DATA, or signal the source map error."
  (let ((mapped (nl-llm-convert-tensor-name tensor-map name '(".weight" ".bias"))))
    (unless mapped
      (error "ValueError: Can not map tensor %s" (nl-llm-convert--python-repr name)))
    (cons mapped data)))

(defun nl-llm-convert-qwen3vl-vision-init (vision-hparams)
  "Apply b13726 Qwen3VLVisionModel.__init__ vision config changes.
Return (UPDATED-HPARAMS DEEPSTACK-MASK), with :null for absent config."
  (if (or (null vision-hparams) (eq vision-hparams :null))
      :null
    (let* ((result (copy-hash-table vision-hparams))
           (missing (make-symbol "missing"))
           (num-pos (gethash "num_position_embeddings" result 2304))
           (patch-size (gethash "patch_size" result 16))
           (indices (gethash "deepstack_visual_indexes" result nil))
           (depth (gethash "depth" result :null))
           (depth-value (if (or (eq depth :null) (not (nl-llm-convert--python-truthy-p depth)))
                            0
                          (if (eq depth t) 1
                            (if (numberp depth) (truncate depth)
                            (let ((digits (nl-llm-convert--python-int-text depth)))
                              (if digits (string-to-number digits)
                                (error "ValueError: invalid literal for int()")))))))
           (mask (make-list (max 0 depth-value) :false)))
      (when (eq (gethash "image_size" result missing) missing)
        (puthash "image_size" (truncate (* (sqrt num-pos) patch-size)) result))
      (puthash "num_attention_heads" (gethash "num_heads" result :null) result)
      (puthash "num_hidden_layers" depth result)
      (unless (or (null indices) (eq indices :null) (listp indices) (stringp indices))
        (error "TypeError: deepstack_visual_indexes is not iterable"))
      (when (eq indices :null)
        (error "TypeError: 'NoneType' object is not iterable"))
      (dolist (index (if (stringp indices) (string-to-list indices) indices))
        (unless (or (integerp index) (eq index t) (eq index :false))
          (error "TypeError: list indices must be integers or slices, not float"))
        (let* ((index (if (eq index t) 1 (if (eq index :false) 0 index)))
               (position (if (< index 0) (+ depth-value index) index)))
          (unless (and (>= position 0) (< position depth-value))
            (error "IndexError: list assignment index out of range"))
          (setcar (nthcdr position mask) t)))
      (list result mask))))

(defun nl-llm-convert-qwen3vl-vision-gguf-operations
    (has-audio-encoder vision-hparams global-config deepstack-layers)
  "Return b13726 Qwen3VLVisionModel.set_gguf_parameters writer calls."
  (unless (hash-table-p global-config)
    (error "AttributeError: 'NoneType' object has no attribute 'get'"))
  (let* ((text-config (gethash "text_config" global-config (make-hash-table :test 'equal)))
         (operations (append
                      (unless (nl-llm-convert--python-truthy-p has-audio-encoder)
                        (list (list 'add_clip_projector_type "qwen3vl_merger")))
                      (list (list 'add_vision_use_gelu t)))))
    (unless (or (null vision-hparams) (eq vision-hparams :null))
      (let ((merge-size (gethash "spatial_merge_size" vision-hparams :null)))
        (unless (eq merge-size :null)
          (let ((value (if (numberp merge-size) (truncate merge-size)
                         (let ((digits (nl-llm-convert--python-int-text merge-size)))
                           (if digits (string-to-number digits)
                             (error "ValueError: invalid literal for int()"))))))
            (setq operations
                  (append operations (list (list 'add_vision_spatial_merge_size value))))))))
    (when (or (null text-config) (eq text-config :null))
      (error "AttributeError: 'NoneType' object has no attribute 'get'"))
    (setq operations
          (append operations
                  (list (list 'add_vision_attention_layernorm_eps
                              (if (hash-table-p text-config)
                                  (gethash "rms_norm_eps" text-config 1e-6)
                                1e-6)))))
    (when (nl-llm-convert--python-truthy-p deepstack-layers)
      (setq operations
            (append operations (list (list 'add_vision_is_deepstack_layers deepstack-layers)))))
    operations))

(defun nl-llm-convert-qwen3vl-filter-tensor-name (name)
  "Apply b13726 Qwen3VLVisionModel.filter_tensors to NAME."
  (cond
   ((or (string-prefix-p "lm_head." name) (string-prefix-p "mtp." name)) nil)
   (t
    (let ((name (if (string-prefix-p "model.visual." name)
                    (concat "visual." (substring name (length "model.visual.")))
                  name)))
      (when (string-prefix-p "visual." name)
        (nl-llm-convert-mmproj-filter-tensor-name name))))))

(defun nl-llm-convert-model-filter-tensor-name (name)
  "Apply b13726 `ModelBase.filter_tensors' name handling to NAME."
  (let ((result (if (string-suffix-p "e_score_correction_bias" name)
                    (replace-regexp-in-string "e_score_correction_bias"
                                              "e_score_correction.bias" name t t)
                  name)))
    (replace-regexp-in-string "language_model\\." "" result t t)))

(defun nl-llm-convert-mmproj-filter-tensor-name (name)
  "Apply b13726 `MmprojModel.filter_tensors' and ModelBase parent rules."
  (unless (string-match-p "language_model\\." name)
    (nl-llm-convert-model-filter-tensor-name name)))

(defun nl-llm-convert-has-fp8-source-scale-p (name tensor-names)
  "Apply b13726 `ModelBase._has_fp8_source_scale' to NAME and TENSOR-NAMES."
  (let* ((without-weight (if (string-suffix-p "weight" name)
                             (substring name 0 (- (length name) (length "weight"))) name))
         (without-dot-weight (if (string-suffix-p ".weight" name)
                                 (substring name 0 (- (length name) (length ".weight"))) name))
         (scale-names (list (concat name "_scale") (concat name "_scale_inv")
                            (concat without-weight "qscale_weight")
                            (concat without-dot-weight ".scale"))))
    (cl-some (lambda (scale-name)
               (if (hash-table-p tensor-names)
                   (not (eq (gethash scale-name tensor-names :missing) :missing))
                 (member scale-name tensor-names)))
             scale-names)))

(defun nl-llm-convert-check-fp8-weight-scales (tensor-dtypes)
  "Apply the initial b13726 `ModelBase.prepare_tensors' FP8 validation loop.
TENSOR-DTYPES is an ordered list of (NAME . DTYPE-NAME) pairs."
  (let ((tensor-names (make-hash-table :test 'equal)))
    (dolist (pair tensor-dtypes) (puthash (car pair) t tensor-names))
    (dolist (pair tensor-dtypes)
      (let ((name (car pair)) (dtype (cdr pair)))
        (when (and (string-suffix-p ".weight" name)
                   (member dtype '("float8_e4m3fn" "float8_e5m2"))
                   (not (nl-llm-convert-has-fp8-source-scale-p name tensor-names)))
          (error "ValueError: Cannot convert FP8 weight %s: source weight scale is missing"
                 (nl-llm-convert--python-repr name)))))
    t))

(defun nl-llm-convert-scale-is-trivial-p (numel float-sum)
  "Apply b13726 `ModelBase._scale_is_trivial' to NUMEL and FLOAT-SUM."
  (and (<= numel 1)
       (< (abs (- (float float-sum) 1.0)) 1e-6)))

(defun nl-llm-convert-scale-tensor-write-plan (scale-name values)
  "Return the b13726 `_write_scale_tensor' payload for SCALE-NAME and VALUES.

VALUES are already represented as flattened single-precision numbers.  Return
nil when b13726 omits a trivial `.input_scale', otherwise return (NAME VALUES)."
  (unless (and (string-suffix-p ".input_scale" scale-name)
               (nl-llm-convert-scale-is-trivial-p
                (length values) (apply #'+ values)))
    (list scale-name values)))

(defun nl-llm-convert-scales-tensor-write-plan (scale-name values)
  "Return the b13726 `_write_scales_tensor' payload for SCALE-NAME and VALUES.

VALUES are flattened single-precision numbers.  b13726 omits an
`.input_scale' tensor when every value is NumPy-allclose to 1.0."
  (unless (and (string-suffix-p ".input_scale" scale-name)
               (cl-every (lambda (value)
                           (and (numberp value) (= value value)
                                (<= (abs (- value 1.0)) 1.1e-5)))
                         values))
    (list scale-name values)))

(defun nl-llm-convert-include-ple-tensor (name ple-only has-ple)
  "Apply b13726 `ModelBase._include_ple_tensor' to NAME and its state.

Return (INCLUDE HAS-PLE), using explicit `:false' for Python false values."
  (let* ((tensor-name (cdr (assoc-string "PER_LAYER_TOKEN_EMBD"
                                         nl-llm-convert--tensor-names)))
         (is-ple (equal name (concat tensor-name ".weight")))
         (found (or has-ple is-ple)))
    (list (if (if ple-only is-ple (not is-ple)) t :false)
          (if found t :false))))

(defun nl-llm-convert-map-fp8-weight-names (tensor-map name)
  "Apply b13726 `ModelBase._map_fp8_weight_names' to NAME and TENSOR-MAP."
  (let ((mapped (nl-llm-convert-tensor-name tensor-map name '(".weight"))))
    (if mapped (list mapped) nil)))

(defun nl-llm-convert-transform-fp8-scale (tensor-map name scale overridden-modifier)
  "Apply b13726 `ModelBase._transform_fp8_scale' to NAME and SCALE.

OVERRIDDEN-MODIFIER indicates that a subclass overrides `modify_tensors'."
  (let ((mapped (nl-llm-convert-map-fp8-weight-names tensor-map name)))
    (if (and (not overridden-modifier) (= (length mapped) 1))
        (list scale)
      :null)))

(defun nl-llm-convert-tag-prec-a4 (hf-name gguf-name global-algo layer-algos prec-a4)
  "Apply b13726 `ModelBase._tag_prec_a4' to the supplied quantization state."
  (let ((name (replace-regexp-in-string "\\.weight\\'" "" hf-name))
        (table (or prec-a4 (make-hash-table :test 'equal)))
        (algo global-algo)
        (found nil))
    (setq name (replace-regexp-in-string "\\.bias\\'" "" name))
    (while (and name (> (length name) 0) (not found))
      (unless (eq (gethash name layer-algos :missing) :missing)
        (setq algo (gethash name layer-algos))
        (setq found t))
      (unless found
        (if (string-match "\\.[^.]*\\'" name)
            (setq name (substring name 0 (match-beginning 0)))
          (setq name ""))))
    (when (equal algo "W4A16_NVFP4")
      (puthash gguf-name :false table))
    table))

(defconst nl-llm-convert--f32-model-tensor-types
  '("FFN_GATE_INP" "FFN_GATE_INP_SHEXP" "POS_EMBD" "TOKEN_TYPES"
    "SSM_CONV1D" "SHORTCONV_CONV" "TIME_MIX_FIRST" "TIME_MIX_W1"
    "TIME_MIX_W2" "TIME_MIX_DECAY_W1" "TIME_MIX_DECAY_W2"
    "TIME_MIX_LERP_FUSED" "POSNET_NORM1" "POSNET_NORM2"
    "V_ENC_EMBD_POS" "A_ENC_EMBD_POS" "ALTUP_CORRECT_COEF"
    "ALTUP_PREDICT_COEF" "SSM_CONV1D_Q" "SSM_CONV1D_K" "SSM_CONV1D_V"
    "INDEXER_PROJ")
  "b13726 `ModelBase._tensor_requires_f32' tensor types.")

(defun nl-llm-convert-format-model-tensor-name (architecture tensor-type bid &optional suffix)
  "Format TENSOR-TYPE for ARCHITECTURE and BID like b13726 `format_tensor_name'."
  (let* ((supported (cdr (assoc-string architecture nl-llm-convert--model-tensors)))
         (template (cdr (assoc-string tensor-type nl-llm-convert--tensor-names)))
         (suffix (or suffix ".weight")))
    (unless (and (member tensor-type supported) template)
      (error "ValueError: Missing MODEL_TENSOR.%s for MODEL_TENSORS of MODEL_ARCH.%s"
             tensor-type architecture))
    (when (and (string-match-p (regexp-quote "{bid}") template) (null bid))
      (error "AssertionError: "))
    (concat (if (string-match-p (regexp-quote "{bid}") template)
                (nl-llm-convert--format-tensor-template template bid)
              template)
            suffix)))

(defun nl-llm-convert-match-model-tensor-name (architecture name tensor-type bid &optional suffix)
  "Match NAME against ARCHITECTURE's TENSOR-TYPE at BID, as b13726 does."
  (let* ((supported (cdr (assoc-string architecture nl-llm-convert--model-tensors)))
         (template (cdr (assoc-string tensor-type nl-llm-convert--tensor-names)))
         (suffix (or suffix ".weight")))
    (when (and (member tensor-type supported) template)
      (if (string-match-p (regexp-quote "{bid}") template)
          (and bid
               (equal name (concat (nl-llm-convert--format-tensor-template template bid)
                                   suffix)))
        (and (null bid) (equal name (concat template suffix)))))))

(defun nl-llm-convert-tensor-requires-f32-p (architecture new-name bid n-dims)
  "Apply b13726 `ModelBase._tensor_requires_f32' to these tensor fields."
  (or (<= n-dims 1)
      (string-suffix-p "_norm.weight" new-name)
      (cl-some (lambda (tensor-type)
                 (nl-llm-convert-match-model-tensor-name
                  architecture new-name tensor-type bid))
               nl-llm-convert--f32-model-tensor-types)
      (not (member (if (> (length new-name) 7)
                       (substring new-name (- (length new-name) 7))
                     new-name)
                   '(".weight" ".lora_a" ".lora_b")))))

(defun nl-llm-convert-tensor-force-quant
    (architecture name new-name bid n-dims fp8-preserved fp8-dequantized fp8-as-q8)
  "Apply b13726 `ModelBase.tensor_force_quant' to the provided FP8 state."
  (cond ((and (>= n-dims 2) (member name fp8-preserved))
         (if (nl-llm-convert-tensor-requires-f32-p architecture new-name bid n-dims)
             "F32"
           "F8_E4M3"))
        ((and fp8-as-q8 (>= n-dims 2) (member name fp8-dequantized)) "Q8_0")
        (t :false)))

(defun nl-llm-convert-fp8-layout-state (hparams preserve-fp8)
  "Apply the opening b13726 `_prepare_fp8_e4m3_tensors' config pass."
  (if (not preserve-fp8)
      :null
    (let* ((quant-value (gethash "quantization_config" hparams))
           (quant-config (if (nl-llm-convert--python-truthy-p quant-value)
                             quant-value (make-hash-table :test 'equal)))
           (group-value (gethash "config_groups" quant-config))
           (groups (if (nl-llm-convert--python-truthy-p group-value)
                       group-value (make-hash-table :test 'equal)))
           (fp8-configs nil)
           (block-size (gethash "weight_block_size" quant-config :missing))
           (unsupported (and (not (eq block-size :missing)) (not (eq block-size :null)))))
      (maphash
       (lambda (_key group)
         (when (and (hash-table-p group)
                    (hash-table-p (gethash "weights" group))
                    (equal (gethash "type" (gethash "weights" group)) "float")
                    (equal (gethash "num_bits" (gethash "weights" group)) 8))
           (push (gethash "weights" group) fp8-configs)
           (let* ((weights (gethash "weights" group))
                  (strategy (gethash "strategy" weights))
                  (block-structure (gethash "block_structure" weights :missing))
                  (group-size (gethash "group_size" weights :missing)))
             (when (or (not (or (null strategy) (eq strategy :null)
                                (member strategy '("tensor" "channel"))))
                       (and (not (eq block-structure :missing)) (not (eq block-structure :null)))
                       (and (not (eq group-size :missing)) (not (eq group-size :null))))
               (setq unsupported t)))))
       groups)
      (list quant-config (nreverse fp8-configs) (if unsupported t :false)))))

(defun nl-llm-convert-fp8-channel-scale-p (weight-shape scale-shape)
  "Return whether SCALE-SHAPE is a b13726 per-output-channel FP8 scale.

This is the `is_channel_scale' predicate in ModelBase's FP8 tensor pass."
  (and (<= 1 (length scale-shape))
       (<= (length scale-shape) (length weight-shape))
       (= (car scale-shape) (car weight-shape))
       (cl-every (lambda (size) (= size 1)) (cdr scale-shape))))

(defun nl-llm-convert-fp8-scale-layout-action
    (weight-name scale-name weight-shape scale-shape unsupported-layout
                 quant-method compressed-tensors)
  "Return b13726's action for this FP8 scale layout.

Return `:accept' for a usable scale, `:skip' for a scale handled by another
quantization path, or the exact ValueError message for an unsupported layout."
  (if (or unsupported-layout
          (and (/= (apply #'* scale-shape) 1)
               (not (nl-llm-convert-fp8-channel-scale-p weight-shape scale-shape))))
      (cond ((and (member quant-method '("modelopt" "modelopt_mixed"))
                  (string-suffix-p "_scale_inv" scale-name))
             :skip)
            (compressed-tensors :skip)
            (t (format "FP8 weight %s has an unsupported block/group scale (scale shape %s, weight shape %s); only per-tensor or per-output-channel scales are supported. Re-run with --fp8-as-q8 to dequantize instead."
                       (nl-llm-convert--python-repr weight-name)
                       (concat "[" (mapconcat #'number-to-string scale-shape ", ") "]")
                       (concat "[" (mapconcat #'number-to-string weight-shape ", ") "]"))))
    :accept))

(defun nl-llm-convert-fp8-can-preserve-p (new-names forced-types)
  "Return whether b13726 permits preserving all NEW-NAMES as FP8 tensors.

FORCED-TYPES is an alist mapping each new tensor name to its forced type."
  (cl-every (lambda (new-name)
              (and (not (string-suffix-p "_norm.weight" new-name))
                   (equal (or (cadr (assoc-string new-name forced-types)) :false)
                          "F8_E4M3")))
            new-names))

(defun nl-llm-convert-fp8-expert-group-plan
    (names weight-dtypes scaled-weights candidates preserved)
  "Apply b13726's expert-group consistency pass to one expert group.

NAMES are the group's weight names.  WEIGHT-DTYPES maps names to dtype
symbols (the FP8 dtype is `float8_e4m3fn').  SCALED-WEIGHTS, CANDIDATES, and
PRESERVED are lists of names; CANDIDATES is an alist mapping candidate
names to the product of their scale shape.  Return a plist containing the
candidate, preserved, and dequantized names after the pass."
  (let* ((dtypes (mapcar (lambda (name) (cdr (assoc-string name weight-dtypes)))
                         names))
         (has-fp8 (member 'float8_e4m3fn dtypes))
         (all-fp8 (and dtypes (cl-every (lambda (dtype)
                                          (eq dtype 'float8_e4m3fn))
                                        dtypes)))
         (fallback nil)
         (projection-sizes nil)
         (new-candidates (copy-sequence candidates))
         (new-preserved (copy-sequence preserved))
         (dequantized nil))
    (when (and has-fp8 (not (and all-fp8
                                (not (cl-some (lambda (name)
                                               (member name scaled-weights))
                                             names)))))
      (dolist (name names)
        (let ((size (cdr (assoc-string name candidates))))
          (when size
            (let* ((parts (split-string name "\\." t))
                   (projection (and (> (length parts) 1)
                                    (nth (- (length parts) 2) parts)))
                   (entry (assoc-string projection projection-sizes)))
              (if entry
                  (unless (member size (cdr entry))
                    (setcdr entry (cons size (cdr entry))))
                (push (cons projection (list size)) projection-sizes))))))
      (setq fallback
            (or (not (cl-every (lambda (name)
                                 (assoc-string name candidates))
                               names))
                (cl-some (lambda (entry) (> (length (cdr entry)) 1))
                         projection-sizes)))
      (when fallback
        (dolist (name names)
          (setq new-candidates (cl-remove name new-candidates
                                          :key #'car :test #'equal)
                new-preserved (delete name new-preserved))
          (unless (member name scaled-weights)
            (push name dequantized)))))
    (list :candidates (mapcar #'car new-candidates)
          :preserved new-preserved
          :dequantized (nreverse dequantized))))

(defun nl-llm-convert-fp8-packed-expert-scale-count (shape mapped-type)
  "Return b13726's scale repeat count for one non-expert FP8 tensor.

SHAPE is the input tensor shape.  MAPPED-TYPE is a GGUF tensor type name;
packed expert projections receive one scale value per leading dimension."
  (if (and (= (length shape) 3)
           (member mapped-type '("FFN_GATE_EXP" "FFN_UP_EXP" "FFN_DOWN_EXP")))
      (car shape)
    1))

(defun nl-llm-convert-fp8-repeat-scale (values repeats)
  "Apply b13726's `np.repeat' scale expansion to flat VALUES REPEATS times."
  (unless (and (integerp repeats) (>= repeats 0))
    (error "ValueError: repeats may not contain negative values"))
  (let (result)
    (dolist (value values)
      (dotimes (_ repeats) (push value result)))
    (nreverse result)))

(defun nl-llm-convert-fp8-merge-expert-scale-arrays (expert-values)
  "Apply b13726's FP8 per-expert scale sort and merge to EXPERT-VALUES.

EXPERT-VALUES contains (EXPERT-ID VALUES) pairs.  Scalar rows become a
vector; channel rows are stacked in expert order."
  (let* ((ordered (cl-stable-sort (copy-sequence expert-values)
                                  (lambda (left right) (< (car left) (car right)))))
         (arrays (mapcar (lambda (entry)
                           (mapcar #'nl-llm-convert--float32
                                   (nl-llm-convert--flatten-list (cadr entry))))
                         ordered)))
    (if (cl-every (lambda (array) (= (length array) 1)) arrays)
        (mapcar #'car arrays)
      (let ((size (and arrays (length (car arrays)))))
        (unless (cl-every (lambda (array) (= (length array) size)) arrays)
          (error "ValueError: all input arrays must have the same shape"))
        arrays))))

(defun nl-llm-convert-fp8-consume-tensor-names (tensor-names consumed)
  "Return b13726's ordered TENSOR-NAMES after popping CONSUMED names."
  (cl-remove-if (lambda (name) (member name consumed)) tensor-names))

(defun nl-llm-convert-fp8-channel-scale-fallback-p (transformed new-names)
  "Return whether b13726 discards a channel-scale TRANSFORMED result.

Use `:none' for Python `None'; an empty list represents an empty result."
  (or (eq transformed :none)
      (/= (length transformed) (length new-names))))

(defun nl-llm-convert-fp8-scale-output-name (new-name scale-suffix)
  "Apply b13726's output-scale `str.replace' to NEW-NAME.

SCALE-SUFFIX is `.scale' or `.input_scale'.  Every `.weight' occurrence is
replaced, matching Python string replacement semantics."
  (replace-regexp-in-string (regexp-quote ".weight") scale-suffix
                            new-name t t))

(defun nl-llm-convert-fp8-expert-input-scale-value (values)
  "Return b13726's Python-float value from a flattened FP8 input scale.

VALUES are the float32 tensor values after scalar validation."
  (unless values
    (error "IndexError: index 0 is out of bounds for an empty FP8 input scale"))
  (nl-llm-convert--float32 (car values)))

;; Constructor behavior ported from llama.cpp b13726, MIT, Copyright (c) 2023-2026 The ggml authors.
(defun nl-llm-convert-modelbase-filter-tensor-name (name)
  "Apply b13726 ModelBase.filter_tensors name rewrites to NAME.

This is the base-class rewrite; architecture-specific filters run before or
after it in subclasses as in the reference class hierarchy."
  (when (string-suffix-p "e_score_correction_bias" name)
    (setq name
          (replace-regexp-in-string
           (regexp-quote "e_score_correction_bias")
           "e_score_correction.bias" name t t)))
  (replace-regexp-in-string (regexp-quote "language_model.") "" name t t))

(defun nl-llm-convert-modelbase-initial-state (options tensor-specs)
  "Return b13726 ModelBase constructor state for OPTIONS and TENSOR-SPECS.

OPTIONS is a hash table of constructor fields. TENSOR-SPECS is an ordered
list of (NAME RANK DTYPE) triples used by `index_tensors' and the ftype
heuristic. Return `(:error MESSAGE)' for constructor validation errors."
  (let* ((concrete (nl-llm-convert--python-truthy-p
                    (gethash "concrete" options t)))
         (mistral (nl-llm-convert--python-truthy-p
                   (gethash "is_mistral_format" options :false)))
         (mistral-installed (nl-llm-convert--python-truthy-p
                             (gethash "mistral_common_installed" options t)))
         (ple-only (nl-llm-convert--python-truthy-p
                    (gethash "ple_only" options :false)))
         (no-ple (nl-llm-convert--python-truthy-p
                  (gethash "no_ple" options :false)))
         (fp8-as-q8 (nl-llm-convert--python-truthy-p
                     (gethash "fp8_as_q8" options :false)))
         (big-endian (nl-llm-convert--python-truthy-p
                      (gethash "is_big_endian" options :false)))
         (eager (nl-llm-convert--python-truthy-p (gethash "eager" options :false))))
    (cond
     ((not concrete)
      (list :error (format "%s should not be directly instantiated"
                           (nl-llm-convert--python-repr
                            (gethash "class_name" options "ModelBase")))))
     ((and mistral (not mistral-installed))
      (list :error (gethash "mistral_import_error" options "Mistral format requires `mistral-common` to be installed. Please run `pip install mistral-common[image,audio]` to install it.")))
     ((and ple-only no-ple)
      (list :error "ple_only and no_ple are mutually exclusive"))
     (t
      (let* ((input-ftype (gethash "ftype" options "GUESSED"))
             (ftype (if (equal input-ftype "GUESSED")
                        (or (cl-loop for spec in tensor-specs
                                     when (>= (nth 1 spec) 2)
                                     thereis (pcase (nth 2 spec)
                                               ("bfloat16" "MOSTLY_BF16")
                                               ("float16" "MOSTLY_F16")
                                               (_ nil)))
                            "MOSTLY_F16")
                      input-ftype))
             (remote (gethash "remote_hf_model_id" options :null))
             (hparams (gethash "hparams" options :missing))
             (state (make-hash-table :test 'equal))
             (writer (make-hash-table :test 'equal)))
        (when (or (eq hparams :missing) (eq hparams :null))
          (setq hparams (gethash "loaded_hparams" options (make-hash-table :test 'equal))))
        (puthash "ple_only" (if ple-only t :false) state)
        (puthash "no_ple" (if no-ple t :false) state)
        (puthash "_has_ple" :false state)
        (puthash "endianess" (if big-endian "BIG" "LITTLE") state)
        (puthash "is_big_endian" (if big-endian t :false) state)
        (puthash "use_temp_file" (gethash "use_temp_file" options :false) state)
        (puthash "ftype" ftype state)
        (puthash "lazy" (if (or (not eager) (not (eq remote :null))) t :false) state)
        (puthash "dry_run" (gethash "dry_run" options :false) state)
        (puthash "remote_hf_model_id" remote state)
        (puthash "sentence_transformers_dense_modules"
                 (gethash "sentence_transformers_dense_modules" options :false) state)
        (puthash "target_model_dir" (gethash "target_model_dir" options :null) state)
        (puthash "fuse_gate_up_exps" (gethash "fuse_gate_up_exps" options :false) state)
        (puthash "fuse_qkv" (gethash "fuse_qkv" options :false) state)
        (puthash "hparams" hparams state)
        (puthash "model_tensors" (mapcar #'car tensor-specs) state)
        (puthash "model_name" (gethash "model_name" options :null) state)
        (puthash "dir_model_card" (gethash "dir_model" options "model-dir") state)
        (puthash "metadata_override" (gethash "metadata_override" options :null) state)
        (puthash "_is_nvfp4" :false state)
        (puthash "_is_mxfp4" :false state)
        (puthash "_nvfp4_global_algo" :null state)
        (puthash "_nvfp4_layer_algo" (make-hash-table :test 'equal) state)
        (puthash "_prec_a4" (make-hash-table :test 'equal) state)
        (puthash "_fp8_as_q8" (if fp8-as-q8 t :false) state)
        (puthash "_preserve_fp8"
                 (if (and (equal input-ftype "GUESSED") (not fp8-as-q8)) t :false)
                 state)
        (puthash "_fp8_dequantized" nil state)
        (puthash "_fp8_e4m3_preserved" nil state)
        (puthash "disable_mistral_community_chat_template"
                 (gethash "disable_mistral_community_chat_template" options :false) state)
        (dolist (entry '(("_gate_exp_buffer" . nil) ("_up_exp_buffer" . nil)
                         ("_unfusable_gate_up_layers" . nil) ("_q_buffer" . nil)
                         ("_k_buffer" . nil) ("_v_buffer" . nil)
                         ("_q_bias_buffer" . nil) ("_k_bias_buffer" . nil)
                         ("_v_bias_buffer" . nil) ("_fusable_qkv_weight_layers" . nil)
                         ("_fusable_qkv_bias_layers" . nil)))
          (puthash (car entry)
                   (if (member (car entry) '("_gate_exp_buffer" "_up_exp_buffer"
                                           "_q_buffer" "_k_buffer" "_v_buffer"
                                           "_q_bias_buffer" "_k_bias_buffer" "_v_bias_buffer"))
                       (make-hash-table :test 'equal) (cdr entry)) state))
        (puthash "path" :null writer)
        (puthash "arch" (gethash "model_arch_name" options "dummy-arch") writer)
        (puthash "endianess" (if big-endian "BIG" "LITTLE") writer)
        (puthash "use_temp_file" (gethash "use_temp_file" options :false) writer)
        (puthash "split_max_tensors" (gethash "split_max_tensors" options 0) writer)
        (puthash "split_max_size" (gethash "split_max_size" options 0) writer)
        (puthash "dry_run" (gethash "dry_run" options :false) writer)
        (puthash "small_first_shard" (gethash "small_first_shard" options :false) writer)
        (puthash "ple_filter" (if (or ple-only no-ple) t :false) writer)
        (list :state state :writer writer))))))

(defun nl-llm-convert-nvfp4-compressed-name-plan (tensor-names)
  "Return b13726 compressed-tensors NVFP4 renames for TENSOR-NAMES.

The result is the final ordered map as (NAME SOURCE INVERT-SCALE) entries.
Existing destinations win; source scale values need reciprocal loaders."
  (let ((entries (mapcar (lambda (name) (list name name :false)) tensor-names))
        (initial-names (copy-sequence tensor-names)))
    (dolist (name initial-names)
      (let ((source (assoc-string name entries)))
        (when source
          (let* ((destination
                  (cond ((string-suffix-p ".weight_packed" name)
                         (substring name 0 (- (length name) (length "_packed"))))
                        ((string-suffix-p ".weight_global_scale" name)
                         (replace-regexp-in-string
                          (regexp-quote ".weight_global_scale") ".weight_scale_2"
                          name t t))
                        ((string-suffix-p ".input_global_scale" name)
                         (replace-regexp-in-string
                          (regexp-quote ".input_global_scale") ".input_scale"
                          name t t))))
                 (inverse (and destination
                               (or (string-suffix-p ".weight_global_scale" name)
                                   (string-suffix-p ".input_global_scale" name)))))
            (when (and destination (not (assoc-string destination entries)))
              (setq entries (delq source entries))
              (setq entries
                    (append entries
                            (list (list destination (nth 1 source)
                                        (if inverse t :false))))))))))
    entries))

(defun nl-llm-convert-nvfp4-weight-action
    (name weight-dtype weight-shape scale-shape scale2-present)
  "Return b13726 `_generate_nvfp4_tensors' action for one WEIGHT.

WEIGHT-DTYPE is a string such as `uint8', `float8_e4m3fn', `float8_e5m2',
or `float16'.  SCALE-SHAPE is nil when `.weight_scale' is absent.  The
result is `skip', (`error' MESSAGE), (`repack' `dense'), or (`repack'
`expert')."
  (let ((scale-name (replace-regexp-in-string
                     (regexp-quote ".weight") ".weight_scale" name t t)))
    (cond
     ((null scale-shape)
      (if (equal weight-dtype "uint8")
          (list "error"
                (format "Cannot convert NVFP4 weight '%s': source block scale '%s' is missing"
                        name scale-name))
        "skip"))
     ((or (member weight-dtype '("float8_e4m3fn" "float8_e5m2"))
          (< (length scale-shape) 2))
      "skip")
     ((or (/= (length weight-shape) 2)
          (/= (nth 0 scale-shape) (nth 0 weight-shape))
          (/= (* (nth 1 scale-shape) 8) (nth 1 weight-shape)))
      (list "error"
            (format "NVFP4 weight '%s' has incompatible shapes: weight %s, scale %s"
                    name (nl-llm-convert--python-list-string weight-shape)
                    (nl-llm-convert--python-list-string scale-shape))))
     ((not scale2-present)
      (list "error"
            (format "Cannot convert NVFP4 weight '%s': source weight scale is missing ('%s')"
                    name (replace-regexp-in-string
                          (regexp-quote ".weight") ".weight_scale_2" name t t))))
     (t (list "repack"
              (if (string-match-p
                   "\\.experts\\.[0-9]+\\.\\(gate_proj\\|up_proj\\|down_proj\\|w1\\|w2\\|w3\\)\\.weight\\'"
                   name)
                  "expert"
                "dense"))))))

(defun nl-llm-convert-nvfp4-expert-key (name)
  "Return (LAYER PROJECTION EXPERT-ID) for a b13726 NVFP4 expert NAME.

Return nil unless NAME matches the expert projection expression used by
`ModelBase._generate_nvfp4_tensors'. Missing layer IDs default to zero;
the source aliases `w1', `w2', and `w3' map to gate, down, and up."
  (when (string-match
         "\\.experts\\.\\([0-9]+\\)\\.\\(gate_proj\\|up_proj\\|down_proj\\|w1\\|w2\\|w3\\)\\.weight\\'"
         name)
    (let* ((expert (string-to-number (match-string 1 name)))
           (projection (match-string 2 name))
           (layer (if (string-match "\\.layers\\.\\([0-9]+\\)\\." name)
                      (string-to-number (match-string 1 name))
                    0))
           (projection (or (cdr (assoc projection
                                       '(("w1" . "gate_proj")
                                         ("w2" . "down_proj")
                                         ("w3" . "up_proj"))))
                           projection)))
      (list layer projection expert))))

(defun nl-llm-convert--python-list-string (values)
  "Return VALUES as a Python-style integer list string."
  (concat "[" (mapconcat #'number-to-string values ", ") "]"))

(defun nl-llm-convert-nvfp4-pack (weight scale)
  "Apply b13726 ModelBase._nvfp4_pack to byte-list WEIGHT and SCALE.

WEIGHT is packed as rows of bytes, eight bytes per NVFP4 block. SCALE holds
one original E4M3 byte per block. Return (RAW-DATA LOGICAL-SHAPE)."
  (let* ((weight-shape (nl-llm-convert--nested-shape weight))
         (scale-shape (nl-llm-convert--nested-shape scale))
         (out-features (car weight-shape))
         (n-blocks (cadr scale-shape)))
    (unless (and (= (length weight-shape) 2) (= (length scale-shape) 2)
                 (= (length (nl-llm-convert--flatten-list weight))
                    (* out-features n-blocks 8))
                 (= (length (nl-llm-convert--flatten-list scale))
                    (* out-features n-blocks))
                 (= (% n-blocks 4) 0))
      (error "ValueError: NVFP4 packed tensor shapes do not match"))
    (let* ((weight-flat (nl-llm-convert--flatten-list weight))
           (scale-flat (nl-llm-convert--flatten-list scale))
           (n-super (/ n-blocks 4)))
      (cl-labels
          ((pack-super (row super)
             (let ((first-block (* super 4)))
               (append
                (cl-loop for offset below 4
                         collect (logand
                                  (nth (+ (* row n-blocks) first-block offset)
                                       scale-flat)
                                  #x7f))
                (cl-loop for block-offset below 4 append
                         (let* ((block (+ first-block block-offset))
                                (values
                                 (cl-loop for byte-index below 8
                                          for packed =
                                          (nth (+ (* row n-blocks 8)
                                                  (* block 8) byte-index)
                                               weight-flat)
                                          append (list (logand packed #x0f)
                                                       (logand (ash packed -4) #x0f)))))
                           (cl-loop for value-index below 8
                                    collect (logior
                                             (nth value-index values)
                                             (ash (nth (+ value-index 8) values)
                                                  4)))))))))
        (list (cl-loop for row below out-features
                       collect (cl-loop for super below n-super
                                        append (pack-super row super)))
              (list out-features (* n-super 64)))))))

(defun nl-llm-convert-nvfp4-repack-plan
    (tensor-map name weight scale scale2 input-scale)
  "Return the b13726 `_repack_nvfp4' writer plan for the supplied tensors.

Return mapped raw NVFP4 bytes, the A4 tag call, and optional scale writes."
  (let* ((new-name (nl-llm-convert-map-tensor-name tensor-map name))
         (packed (nl-llm-convert-nvfp4-pack weight scale))
         (raw (car packed))
         (scale-name (replace-regexp-in-string (regexp-quote ".weight") ".scale"
                                               new-name t t))
         (input-name (replace-regexp-in-string
                      (regexp-quote ".weight") ".input_scale" new-name t t))
         (scale-values (mapcar #'nl-llm-convert--float32
                               (nl-llm-convert--flatten-list scale2)))
         (input-values (mapcar #'nl-llm-convert--float32
                               (nl-llm-convert--flatten-list input-scale))))
    (list (list new-name raw "NVFP4")
          (list name new-name)
          (or (nl-llm-convert-scale-tensor-write-plan scale-name scale-values)
              :null)
          (or (nl-llm-convert-scale-tensor-write-plan input-name input-values)
              :null))))

(defun nl-llm-convert-nvfp4-flush-expert-plan
    (tensor-map bid projection source-name expert-blocks scales input-scales)
  "Return the b13726 `_flush_nvfp4_experts' writes for one expert group.

Each input is a sequence of (EXPERT-ID DATA) pairs.  Sort each sequence by
expert id, stack the raw blocks, and plan the merged scale writes."
  (let* ((ordered-blocks (sort (copy-sequence expert-blocks)
                               (lambda (left right) (< (car left) (car right)))))
         (ordered-scales (sort (copy-sequence scales)
                               (lambda (left right) (< (car left) (car right)))))
         (ordered-inputs (sort (copy-sequence input-scales)
                               (lambda (left right) (< (car left) (car right)))))
         (merged-name (format "model.layers.%d.mlp.experts.%s.weight"
                              bid projection))
         (new-name (nl-llm-convert-map-tensor-name tensor-map merged-name))
         (scale-name (replace-regexp-in-string (regexp-quote ".weight") ".scale"
                                               new-name t t))
         (input-name (replace-regexp-in-string
                      (regexp-quote ".weight") ".input_scale" new-name t t))
         (scale-values (mapcar (lambda (entry)
                                 (nl-llm-convert--float32 (cadr entry)))
                               ordered-scales))
         (input-values (mapcar (lambda (entry)
                                 (nl-llm-convert--float32 (cadr entry)))
                               ordered-inputs)))
    (list (list new-name (mapcar #'cadr ordered-blocks) "NVFP4")
          (list source-name new-name)
          (or (nl-llm-convert-scales-tensor-write-plan scale-name scale-values)
              :null)
          (or (nl-llm-convert-scales-tensor-write-plan input-name input-values)
              :null))))

(defun nl-llm-convert--nvfp4-plan-events (plan)
  "Convert one b13726 NVFP4 PLAN into ordered writer and tag events."
  (append
   (list (list "add_tensor" (car (nth 0 plan)) (nth 1 (nth 0 plan))
               (nth 2 (nth 0 plan)))
         (list "tag_prec_a4" (car (nth 1 plan)) (nth 1 (nth 1 plan))))
   (cl-loop for write in (nthcdr 2 plan)
            unless (eq write :null)
            collect (list "add_tensor" (car write) (cadr write) nil))))

(defun nl-llm-convert--nvfp4-sum-f32 (values)
  "Return b13726's float32 sum of nested VALUES."
  (let ((flat (mapcar #'nl-llm-convert--float32
                      (nl-llm-convert--flatten-list values))))
    (nl-llm-convert--float32 (apply #'+ flat))))

(defun nl-llm-convert-nvfp4-generate-plan (tensor-map tensor-records n-experts)
  "Apply the b13726 NVFP4 generation loop to TENSOR-RECORDS.

TENSOR-RECORDS is an ordered list of (NAME DTYPE DATA) records. DATA is a
nested list; associated `.weight_scale', `.weight_scale_2', and optional
`.input_scale' records are looked up by their source names. Return
(WRITER-EVENTS REMAINING-NAMES), preserving source iteration and flush order.
N-EXPERTS is the configured expert count, or nil/zero when unknown."
  (let* ((names (mapcar #'car tensor-records))
         (consumed nil)
         (events nil)
         (groups (make-hash-table :test 'equal))
         (group-order nil)
         (failed nil))
    (cl-labels
        ((record (name) (assoc-string name tensor-records))
         (source-name (name suffix)
           (replace-regexp-in-string (regexp-quote ".weight") suffix name t t))
         (emit-plan (plan)
           (setq events
                 (append events (nl-llm-convert--nvfp4-plan-events plan))))
         (flush-group (key bid projection)
           (let ((group (gethash key groups)))
             (emit-plan
              (nl-llm-convert-nvfp4-flush-expert-plan
               tensor-map bid projection (nth 3 group)
               (nreverse (nth 0 group))
               (nreverse (nth 1 group))
               (nreverse (nth 2 group))))
             (remhash key groups)
             (setq group-order (delete key group-order))))
         (flush-all ()
           (while group-order
             (let* ((key (car group-order))
                    (bid (car key))
                    (projection (cadr key)))
               (flush-group key bid projection)))))
      (dolist (entry tensor-records)
        (let ((name (car entry)))
          (when (and (not failed) (string-suffix-p ".weight" name))
            (let* ((weight-data (nth 2 entry))
                   (scale-name (source-name name ".weight_scale"))
                   (scale-entry (record scale-name))
                   (scale-data (and scale-entry (nth 2 scale-entry)))
                   (scale2-name (source-name name ".weight_scale_2"))
                   (scale2-entry (record scale2-name))
                   (input-name (source-name name ".input_scale"))
                   (input-entry (record input-name))
                   (action
                    (nl-llm-convert-nvfp4-weight-action
                     name (nth 1 entry)
                     (nl-llm-convert--nested-shape weight-data)
                     (and scale-entry
                          (nl-llm-convert--nested-shape scale-data))
                     (and scale2-entry t))))
              (cond
               ((stringp action) nil)
               ((equal (car action) "error")
                (setq failed action))
               ((equal (car action) "repack")
                (setq consumed (append consumed (list name scale-name
                                                      scale2-name)))
                (when input-entry
                  (setq consumed (append consumed (list input-name))))
                (let* ((scale2-data (nth 2 scale2-entry))
                       (input-data (if input-entry (nth 2 input-entry) 1.0))
                       (packed (nl-llm-convert-nvfp4-pack
                                weight-data scale-data))
                       (expert (nl-llm-convert-nvfp4-expert-key name)))
                  (if (not expert)
                      (emit-plan
                       (nl-llm-convert-nvfp4-repack-plan
                        tensor-map name weight-data scale-data
                        scale2-data input-data))
                    (let* ((bid (nth 0 expert))
                           (projection (nth 1 expert))
                           (expert-id (nth 2 expert))
                           (key (list bid projection))
                           (group (gethash key groups)))
                      (unless group
                        (setq group (list nil nil nil name))
                        (puthash key group groups)
                        (setq group-order (append group-order (list key))))
                      (push (list expert-id (car packed)) (nth 0 group))
                      (push (list expert-id
                                  (nl-llm-convert--nvfp4-sum-f32 scale2-data))
                            (nth 1 group))
                      (push (list expert-id
                                  (nl-llm-convert--nvfp4-sum-f32 input-data))
                            (nth 2 group))
                      (when (and (numberp n-experts) (> n-experts 0)
                                 (>= (length (nth 0 group)) n-experts))
                        (flush-group key bid projection)))))))))))
      (unless failed (flush-all))
      (let ((remaining
             (if failed
                 names
               (cl-remove-if
                (lambda (name)
                  (or (member name consumed)
                      (string-suffix-p ".k_scale" name)
                      (string-suffix-p ".v_scale" name)))
                names))))
        (if failed
            (list "error" (cadr failed) events remaining)
          (list events remaining))))))

(defun nl-llm-convert-validate-required-scales (tensor-records ple-only)
  "Apply b13726's final F8/NVFP4 required-scale validation.

TENSOR-RECORDS is an ordered list of (NAME DTYPE-NAME) pairs representing
all tensors across writer shards. Return nil when every F8_E4M3 and NVFP4
tensor has its `.scale' companion, or (`error' MESSAGE) for the first
missing scale. In PLE-ONLY mode, skip the per-layer embedding tensor."
  (let ((tensor-names (mapcar #'car tensor-records)))
    (catch 'result
      (dolist (entry tensor-records)
        (let ((name (car entry))
              (dtype (cadr entry)))
          (unless (and ple-only
                       (eq t (car (nl-llm-convert-include-ple-tensor
                                   name t nil))))
            (when (member dtype '("F8_E4M3" "NVFP4"))
              (let ((scale-name
                     (concat (if (string-suffix-p ".weight" name)
                                 (substring name 0 (- (length name) 7))
                               name)
                             ".scale")))
                (unless (member scale-name tensor-names)
                  (throw 'result
                         (list "error"
                               (format
                                "Cannot export %s as %s: required scale tensor %s is missing (implicit unit scales are not supported)"
                                (nl-llm-convert--python-repr name) dtype
                                (nl-llm-convert--python-repr scale-name))))))))))
      nil)))

(defun nl-llm-convert-fp8-input-scale-name (weight-name model-tensor-names)
  "Return the first b13726 FP8 input-scale name for WEIGHT-NAME.

Search `input_scale', `activation_scale', `_activation_scale', then
`qscale_act', accepting either a hash table or list of source tensor names.
Return nil when none of the four names exists."
  (let* ((prefix (if (string-suffix-p ".weight" weight-name)
                     (substring weight-name 0 (- (length weight-name) 7))
                   weight-name))
         (candidates (list (concat prefix ".input_scale")
                           (concat prefix ".activation_scale")
                           (concat prefix "_activation_scale")
                           (concat prefix ".qscale_act"))))
    (cl-loop for name in candidates
             when (if (hash-table-p model-tensor-names)
                      (not (eq (gethash name model-tensor-names :missing)
                               :missing))
                    (member name model-tensor-names))
             return name)))

(defun nl-llm-convert-fp8-input-scale-shape-error (name shape)
  "Return the b13726 FP8 input-scale error for NAME and tensor SHAPE.

Any shape with exactly one element is accepted, including scalar and
singleton multi-axis shapes. Return nil for accepted shapes."
  (unless (= (apply #'* shape) 1)
    (list "error"
          (format "FP8 input scale %s must be a scalar"
                  (nl-llm-convert--python-repr name)))))

(defun nl-llm-convert-fp8-merged-expert-name (weight-name)
  "Apply the b13726 FP8 expert-pattern substitution to WEIGHT-NAME.

Each path component ending in `experts', including named variants such as
`shared_experts', has its following numeric expert index removed."
  (let ((pattern "\\(\\.[^.]*experts\\)\\.[0-9]+\\.")
        (start 0)
        (pieces nil))
    (while (string-match pattern weight-name start)
      (push (substring weight-name start (match-beginning 0)) pieces)
      (push (concat (match-string 1 weight-name) ".") pieces)
      (setq start (match-end 0)))
    (if pieces
        (concat (apply #'concat (nreverse pieces))
                (substring weight-name start))
      weight-name)))

(defconst nl-llm-convert--fp8-scale-model-types
  '("ATTN_Q" "ATTN_K" "ATTN_V" "ATTN_OUT" "ATTN_QKV" "ATTN_GATE"
    "FFN_GATE" "FFN_UP" "FFN_DOWN" "FFN_GATE_SHEXP" "FFN_UP_SHEXP"
    "FFN_DOWN_SHEXP" "FFN_GATE_EXP" "FFN_UP_EXP" "FFN_DOWN_EXP"
    "SSM_IN" "SSM_OUT" "SSM_ALPHA" "SSM_BETA" "NEXTN_EH_PROJ"
    "NEXTN_SHARED_HEAD_HEAD" "OUTPUT")
  "Model tensor types accepted by b13726's FP8 scale-preservation pass.")

(defun nl-llm-convert-fp8-scale-target-types-supported-p (type-names)
  "Return whether every mapped TYPE-NAMES entry is in b13726's FP8 allowlist.

TYPE-NAMES contains GGUF model-tensor enum names or nil for an unmapped
tensor. An unmapped or unsupported type makes the result nil."
  (and type-names
       (cl-every (lambda (type)
                   (member type nl-llm-convert--fp8-scale-model-types))
                 type-names)))

(defun nl-llm-convert-fp8-scale-weight-name (scale-name model-tensor-names)
  "Resolve SCALE-NAME to its b13726 FP8 weight when present in the model."
  (let ((weight-name
         (cond ((string-suffix-p ".weight_scale" scale-name)
                (substring scale-name 0 (- (length scale-name) (length "_scale"))))
               ((string-suffix-p "_scale_inv" scale-name)
                (substring scale-name 0 (- (length scale-name) (length "_scale_inv"))))
               ((string-suffix-p ".qscale_weight" scale-name)
                (concat (substring scale-name 0 (- (length scale-name)
                                                   (length "qscale_weight"))) "weight")))))
    (if (and weight-name
             (if (hash-table-p model-tensor-names)
                 (gethash weight-name model-tensor-names)
               (member weight-name model-tensor-names)))
        weight-name
      :null)))

(defun nl-llm-convert-prepare-kv-cache-scales (tensor-map tensor-records)
  "Plan b13726 `ModelBase._prepare_kv_cache_scales' for TENSOR-RECORDS.

TENSOR-RECORDS is an ordered list of (SOURCE-NAME . DESCRIPTOR), where each
descriptor is a hash table with `dtype' and `values'.  Return the source names
that remain and the canonical GGUF scale tensors that should be written."
  (let ((remaining nil) (written nil))
    (dolist (entry tensor-records)
      (let* ((name (car entry))
             (descriptor (cdr entry))
             (suffix-p (or (string-suffix-p ".k_scale" name)
                           (string-suffix-p ".v_scale" name)))
             (mapped (and suffix-p
                          (nl-llm-convert-tensor-type-and-name
                           tensor-map name '(".k_scale" ".v_scale"))))
             (tensor-type (car-safe mapped))
             (target-name (cdr-safe mapped)))
        (if (not (and mapped
                      (member tensor-type '("ATTN_K" "ATTN_V" "ATTN_QKV"))) )
            (push name remaining)
          (let* ((parts (split-string target-name "\\."))
                 (block-id (string-to-number (nth 1 parts)))
                 (is-k (string-suffix-p ".k_scale" name))
                 (scale-type (if is-k "ATTN_K" "ATTN_V"))
                 (scale-suffix (if is-k ".k_scale" ".v_scale"))
                 (template (cdr (assoc-string scale-type nl-llm-convert--tensor-names)))
                 (new-name (concat (nl-llm-convert--format-tensor-template
                                    template block-id) scale-suffix))
                 (dtype (gethash "dtype" descriptor))
                 (values (gethash "values" descriptor)))
            (unless (and (member dtype '("bfloat16" "float32")) (= (length values) 1))
              (error "ValueError: KV cache scale %s must be a scalar BF16 or FP32 tensor"
                     (nl-llm-convert--python-repr name)))
            (let ((value (float (car values))))
              (unless (and (= value value) (< (abs value) 1.7976931348623157e+308)
                           (/= value 0.0))
                (error "ValueError: KV cache scale %s must be finite and nonzero"
                       (nl-llm-convert--python-repr name)))
              (push (list new-name (list value)) written))))))
    (list (nreverse remaining) (nreverse written))))

(defun nl-llm-convert-is-nvfp4-compressed-tensors-p (quant-method quant-format groups)
  "Apply b13726 `ModelBase._is_nvfp4_compressed_tensors' to its arguments."
  (cond ((not (equal quant-method "compressed-tensors")) nil)
        ((equal quant-format "nvfp4-pack-quantized") t)
        ((or (not (equal quant-format "mixed-precision"))
             (not (nl-llm-convert--python-truthy-p groups))) nil)
        (t (let ((found nil))
             (if (hash-table-p groups)
                 (maphash (lambda (_key group)
                            (when (and (hash-table-p group)
                                       (equal (gethash "format" group)
                                              "nvfp4-pack-quantized"))
                              (setq found t)))
                          groups)
               (dolist (entry groups)
                 (let ((group (cdr entry)))
                   (when (and (hash-table-p group)
                              (equal (gethash "format" group) "nvfp4-pack-quantized"))
                     (setq found t)))))
             found))))

(defun nl-llm-convert-prepare-quantization-state (hparams directory source-tensor-names)
  "Apply b13726 `prepare_tensors' quantization detection and layer tagging."
  (let* ((params (copy-hash-table hparams))
         (quantization-config (gethash "quantization_config" params))
         (quantization-config (if (nl-llm-convert--python-truthy-p quantization-config)
                                  quantization-config (make-hash-table :test 'equal)))
         (quant-algo (gethash "quant_algo" quantization-config :null))
         (quant-method (gethash "quant_method" quantization-config :null))
         (quant-format (gethash "format" quantization-config :null))
         (quant-groups (gethash "config_groups" quantization-config))
         (quant-layers (gethash "quantized_layers" quantization-config))
         (quant-groups (if (nl-llm-convert--python-truthy-p quant-groups)
                           quant-groups (make-hash-table :test 'equal)))
         (quant-layers (if (nl-llm-convert--python-truthy-p quant-layers)
                           quant-layers (make-hash-table :test 'equal)))
         (config-path (expand-file-name "hf_quant_config.json" directory)))
    (when (and (or (not (nl-llm-convert--python-truthy-p quant-algo))
                   (not (nl-llm-convert--python-truthy-p quant-layers)))
               (file-exists-p config-path))
      (let* ((config (with-temp-buffer
                       (insert-file-contents config-path)
                       (json-parse-buffer :object-type 'hash-table :array-type 'list
                                          :null-object :null :false-object :false)))
             (quant-config (gethash "quantization" config))
             (quant-config (if (nl-llm-convert--python-truthy-p quant-config)
                               quant-config (make-hash-table :test 'equal)))
             (producer (gethash "producer" config))
             (producer (if (nl-llm-convert--python-truthy-p producer)
                           producer (make-hash-table :test 'equal)))
             (producer-name (gethash "name" producer)))
        (unless (nl-llm-convert--python-truthy-p producer-name)
          (setq producer-name ""))
        (setq producer-name (downcase producer-name))
        (when (eq quant-method :null)
          (unless (hash-table-p (gethash "quantization_config" params))
            (puthash "quantization_config" (make-hash-table :test 'equal) params))
          (setq quantization-config (gethash "quantization_config" params))
          (puthash "quant_method" producer-name quantization-config)
          (setq quant-method producer-name))
        (setq quant-algo (gethash "quant_algo" quant-config quant-algo)
              quant-method (gethash "quant_method" quant-config quant-method)
              quant-format (gethash "format" quant-config quant-format))
        (let ((value (gethash "config_groups" quant-config quant-groups)))
          (setq quant-groups (if (nl-llm-convert--python-truthy-p value)
                                 value (make-hash-table :test 'equal))))
        (let ((value (gethash "quantized_layers" quant-config quant-layers)))
          (setq quant-layers (if (nl-llm-convert--python-truthy-p value)
                                 value (make-hash-table :test 'equal))))))
    (let* ((compressed-p (or
                          (nl-llm-convert-is-nvfp4-compressed-tensors-p
                           quant-method quant-format quant-groups)
                          (equal (gethash "moe_quant_format" quantization-config)
                                 "nvfp4-pack-quantized")))
           (has-layer-nvfp4
            (let ((found nil))
              (when (hash-table-p quant-layers)
                (maphash (lambda (_key value)
                           (when (and (hash-table-p value)
                                      (string-suffix-p "NVFP4"
                                                       (format "%s" (gethash "quant_algo" value :null))))
                             (setq found t))) quant-layers))
              found))
           (effective-algo (if (and (not (equal quant-algo "NVFP4"))
                                    (or compressed-p has-layer-nvfp4))
                               "NVFP4" quant-algo))
           (is-nvfp4 (member effective-algo '("NVFP4" "W4A16_NVFP4")))
           (is-mxfp4 (equal quant-method "mxfp4"))
           (layer-algo (make-hash-table :test 'equal)))
      (when (nl-llm-convert--python-truthy-p quant-layers)
        (unless (hash-table-p quant-layers)
          (error "AttributeError: 'list' object has no attribute 'items'"))
        (let ((algorithms (make-hash-table :test 'equal)) (matched (make-hash-table :test 'equal)))
          (maphash (lambda (module value)
                     (when (hash-table-p value)
                       (puthash module (gethash "quant_algo" value :null) algorithms))) quant-layers)
          (when (hash-table-p source-tensor-names)
            (maphash
             (lambda (source filtered)
               (let ((module source) (found nil))
                 (while (and (not found) (string-match "\\.[^.]*\\'" module))
                   (setq module (substring module 0 (match-beginning 0)))
                   (when (not (eq (gethash module algorithms :missing) :missing))
                     (setq found t)))
                 (when found
                   (puthash module t matched)
                   (unless (or (null filtered) (eq filtered :null))
                     (let ((name (replace-regexp-in-string "\\.weight\\'" "" filtered)))
                       (setq name (replace-regexp-in-string "\\.bias\\'" "" name))
                       (puthash name (gethash module algorithms) layer-algo))))))
             source-tensor-names))
          (let ((unmatched nil))
            (maphash (lambda (module _algo)
                       (unless (not (eq (gethash module matched :missing) :missing))
                         (push module unmatched))) algorithms)
            (when unmatched
              (error "AssertionError: quantized_layers entries not in the model tensors: [%s]"
                     (mapconcat #'nl-llm-convert--python-repr
                                (sort unmatched #'string<) ", "))))))
      (list params quant-algo quant-method quant-format quant-groups quant-layers
            (if compressed-p t :false) effective-algo
            (if is-nvfp4 t :false) (if is-mxfp4 t :false)
            layer-algo))))

(defun nl-llm-convert--mmproj-find-param (hparams keys optional)
  "Apply b13726 `MmprojModel._find_param' to HPARAMS and KEYS."
  (unless (hash-table-p hparams)
    (error "AssertionError"))
  (let* ((missing (make-symbol "missing")) (found missing))
    (dolist (key keys)
      (when (and (eq found missing) (not (eq (gethash key hparams missing) missing)))
        (setq found (gethash key hparams))))
    (if (eq found missing)
        (if optional :null
          (error "KeyError: could not find any of: %s"
                 (concat "[" (mapconcat #'nl-llm-convert--python-repr keys ", ") "]")))
      found)))

(defun nl-llm-convert-mmproj-configs (global-config hparams is-mistral)
  "Return the vision and audio config values selected by b13726 MmprojModel."
  (unless (hash-table-p global-config)
    (error "AttributeError: 'NoneType' object has no attribute 'get'"))
  (unless (hash-table-p hparams)
    (error "TypeError: argument of type 'NoneType' is not iterable"))
  (let* ((vision-key (if (nl-llm-convert--python-truthy-p is-mistral)
                         "vision_encoder" "vision_config"))
         (audio-key (if (not (eq (gethash "whisper_config" hparams :missing) :missing))
                        "whisper_config" "audio_config")))
    (list (gethash vision-key global-config :null)
          (gethash audio-key global-config :null))))

(defun nl-llm-convert--mmproj-fill-template (filename output-type)
  "Apply b13726 GGUF output-type substitutions in FILENAME."
  (let* ((lower (downcase output-type))
         (upper (upcase output-type))
         (left-token "__NL_LBRACE_ESC__")
         (right-token "__NL_RBRACE_ESC__")
         (result (replace-regexp-in-string "{{" left-token filename t t)))
    (setq result (replace-regexp-in-string "}}" right-token result t t))
    (let ((case-fold-search nil))
      (dolist (pair `(("{}" . ,lower) ("{0}" . ,lower) ("{outtype}" . ,lower)
                      ("{ftype}" . ,lower) ("{OUTTYPE}" . ,upper) ("{FTYPE}" . ,upper)))
        (setq result (replace-regexp-in-string (regexp-quote (car pair))
                                               (cdr pair) result t t))))
    (when (string-match "{\\([^{}]*\\)}" result)
      (error "KeyError: '%s'" (match-string 1 result)))
    (when (string-match "[{}]" result)
      (error "ValueError: Single '%s' encountered in format string"
             (match-string 0 result)))
    (setq result (replace-regexp-in-string left-token "{" result t t))
    (replace-regexp-in-string right-token "}" result t t)))

(defun nl-llm-convert-mmproj-output-filename
    (fname-out directory-p ftype-name model-name base-name finetune version)
  "Return b13726 `MmprojModel.prepare_metadata' output filename."
  (let* ((underscore (string-match "_" ftype-name))
         (output-type (if underscore (substring ftype-name (1+ underscore)) "")))
    (if (nl-llm-convert--python-truthy-p directory-p)
        (let ((stem (nl-llm-convert-gguf-naming-convention
                     model-name base-name finetune version nil output-type nil)))
          (concat (file-name-as-directory fname-out) "mmproj-" stem ".gguf"))
      (let* ((directory (or (file-name-directory fname-out) ""))
             (basename (file-name-nondirectory fname-out)))
        (concat directory (nl-llm-convert--mmproj-fill-template basename output-type))))))

(defun nl-llm-convert--mmproj-load-config-into (destination directory filename nested-key)
  "Read FILENAME like b13726 and merge its NESTED-KEY dictionary into DESTINATION."
  (let ((path (expand-file-name filename directory)))
    (when (file-exists-p path)
      (let ((config (with-temp-buffer
                      (insert-file-contents path)
                      (json-parse-buffer :object-type 'hash-table :array-type 'list
                                         :null-object :null :false-object :false))))
        (unless (hash-table-p config)
          (error "TypeError: config file must contain an object"))
        (let ((nested (gethash nested-key config :missing)))
          (unless (eq nested :missing)
            (unless (hash-table-p nested)
              (error "TypeError: nested processor config must be an object"))
            (maphash (lambda (key value) (puthash key value config)) nested)))
        (maphash (lambda (key value) (puthash key value destination)) config))))
  destination)

(defun nl-llm-convert-mmproj-init-state
    (hparams model-arch is-mistral has-audio has-vision directory)
  "Apply b13726 MmprojModel.__init__ configuration and preprocessor setup."
  (unless (equal model-arch "MMPROJ")
    (error "TypeError: MmprojModel must be subclassed with model_arch = gguf.MODEL_ARCH.MMPROJ"))
  (let* ((params (copy-hash-table hparams))
         (mistral-p (nl-llm-convert--python-truthy-p is-mistral))
         (vision-key (if mistral-p "vision_encoder" "vision_config"))
         (audio-key (if (not (eq (gethash "whisper_config" params :missing) :missing))
                        "whisper_config" "audio_config"))
         (n-embd-text 0)
         (global-config nil) (vision :null) (audio :null)
         (block-count nil) (preprocessor (make-hash-table :test 'equal)))
    (if mistral-p
        (setq n-embd-text (gethash "dim" params 0))
      (progn
        (unless (not (eq (gethash "text_config" params :missing) :missing))
          (puthash "text_config" (make-hash-table :test 'equal) params))
        (unless (not (eq (gethash "audio_config" params :missing) :missing))
          (puthash "audio_config" (make-hash-table :test 'equal) params))
        (let ((text-config (gethash "text_config" params))
              (merged (copy-hash-table params)))
          (unless (hash-table-p text-config)
            (error "TypeError: 'NoneType' object is not a mapping"))
          (maphash (lambda (key value) (puthash key value merged)) text-config)
          (let ((missing (make-symbol "missing")))
            (setq n-embd-text
                  (let ((value (gethash "hidden_size" merged missing)))
                    (if (eq value missing) (gethash "n_embd" merged 0) value)))))))
    (unless (and (numberp n-embd-text) (> n-embd-text 0))
      (error "AssertionError: n_embd not found in hparams"))
    (setq global-config (copy-hash-table params))
    (setq vision (gethash vision-key global-config :null))
    (setq audio (gethash audio-key global-config :null))
    (when (and (eq vision :null) (eq audio :null))
      (error "ValueError: vision_config / audio_config not found in hparams"))
    (setq params (if (nl-llm-convert--python-truthy-p vision) vision
                   (if (nl-llm-convert--python-truthy-p audio) audio params)))
    (setq block-count
          (if (and (nl-llm-convert--python-truthy-p has-audio)
                   (nl-llm-convert--python-truthy-p has-vision))
              128
            (let ((value
                   (nl-llm-convert-find-hparam
                    params '("n_layers" "num_hidden_layers" "n_layer" "num_layers" "depth"
                             "layers" "encoder_layers" "vt_num_hidden_layers") t)))
              (if (null value) :null value))))
    (nl-llm-convert--mmproj-load-config-into
     preprocessor directory "preprocessor_config.json" "media_proc_cfg")
    (nl-llm-convert--mmproj-load-config-into
     preprocessor directory "processor_config.json" "image_processor")
    (list params n-embd-text global-config vision audio block-count preprocessor)))

(defun nl-llm-convert-mmproj-gguf-operations
    (ftype has-vision has-audio vision-hparams audio-hparams n-embd-text
           n-block-keys is-mistral preprocessor-config mistral-image-mean mistral-image-std)
  "Return b13726 `MmprojModel.set_gguf_parameters' writer calls."
  (let ((operations (list (list 'add_file_type ftype))))
    (when (nl-llm-convert--python-truthy-p has-vision)
      (unless (hash-table-p vision-hparams) (error "AssertionError"))
      (setq operations
            (append operations
                    (list (list 'add_clip_has_vision_encoder t)
                          (list 'add_vision_projection_dim n-embd-text))))
      (let ((image-size (nl-llm-convert--mmproj-find-param vision-hparams '("image_size") nil)))
        (setq operations
              (append operations
                      (list (list 'add_vision_image_size image-size)
                            (list 'add_vision_patch_size
                                  (nl-llm-convert--mmproj-find-param vision-hparams '("patch_size") nil))
                            (list 'add_vision_embedding_length
                                  (nl-llm-convert--mmproj-find-param
                                   vision-hparams '("hidden_size" "width" "vt_hidden_size") nil))
                            (list 'add_vision_feed_forward_length
                                  (nl-llm-convert--mmproj-find-param
                                   vision-hparams '("intermediate_size" "vt_intermediate_size") nil))
                            (list 'add_vision_block_count
                                  (nl-llm-convert--mmproj-find-param vision-hparams n-block-keys nil))
                            (list 'add_vision_head_count
                                  (nl-llm-convert--mmproj-find-param
                                   vision-hparams '("num_attention_heads" "num_heads" "heads"
                                                    "vt_num_attention_heads") nil))
                            (list 'add_vision_image_mean
                                  (if (nl-llm-convert--python-truthy-p is-mistral)
                                      mistral-image-mean
                                    (let ((value (gethash "image_mean" preprocessor-config :missing)))
                                      (if (eq value :missing)
                                          (signal 'error (list "KeyError: 'image_mean'")) value))))
                            (list 'add_vision_image_std
                                  (if (nl-llm-convert--python-truthy-p is-mistral)
                                      mistral-image-std
                                    (let ((value (gethash "image_std" preprocessor-config :missing)))
                                      (if (eq value :missing)
                                          (signal 'error (list "KeyError: 'image_std'")) value)))))))))
    (when (nl-llm-convert--python-truthy-p has-audio)
      (unless (hash-table-p audio-hparams) (error "AssertionError"))
      (setq operations
            (append operations
                    (list (list 'add_clip_has_audio_encoder t)
                          (list 'add_audio_projection_dim n-embd-text)
                          (list 'add_audio_embedding_length
                                (nl-llm-convert--mmproj-find-param audio-hparams '("hidden_size") nil))
                          (list 'add_audio_feed_forward_length
                                (nl-llm-convert--mmproj-find-param audio-hparams '("intermediate_size") nil))
                          (list 'add_audio_block_count
                                (nl-llm-convert--mmproj-find-param audio-hparams n-block-keys nil))
                          (list 'add_audio_head_count
                                (nl-llm-convert--mmproj-find-param audio-hparams '("num_attention_heads") nil))))))
    (unless (or (nl-llm-convert--python-truthy-p has-vision)
                (nl-llm-convert--python-truthy-p has-audio))
      (error "ValueError: MmprojModel must have either vision or audio encoder"))
    operations))

(defun nl-llm-convert-bailingmoe3-block-count (hparams no-mtp)
  "Return b13726 BailingMoeV3Model.__init__ block count."
  (+ (gethash "num_hidden_layers" hparams)
     (if (nl-llm-convert--python-truthy-p no-mtp)
         0
       (let ((nextn (gethash "num_nextn_predict_layers" hparams 0)))
         (if (or (eq nextn :null) (not (nl-llm-convert--python-truthy-p nextn))) 0 nextn)))))

(defun nl-llm-convert-bailingmoe3vl-index-hparams (hparams)
  "Apply b13726 BailingMoeV3VLModel.index_tensors text config hoisting."
  (let ((result (copy-hash-table hparams))
        (text-config (gethash "text_config" hparams :missing)))
    (unless (eq text-config :missing)
      (unless (hash-table-p text-config)
        (error "TypeError: 'text_config' must be a mapping"))
      (maphash (lambda (key value) (puthash key value result)) text-config))
    result))

(defun nl-llm-convert-bailingmoe3-simple-modify (name data block-id full-attention)
  "Apply the ordinary tensor rewrite branches in b13726 BailingMoeV3Model.
Handle convolution reshaping, `A_log' exponentiation, `dt_bias' renaming,
and attention-dependent `f_proj' and `g_proj' output names."
  (let ((shape (nl-llm-convert--nested-shape data)))
    (cond
     ((and (or (string-suffix-p ".q_conv1d.weight" name)
               (string-suffix-p ".k_conv1d.weight" name)
               (string-suffix-p ".v_conv1d.weight" name))
           (memq (length shape) '(2 3)))
      (let ((d-inner (car shape)) (d-conv (car (last shape))))
        (cons name (nl-llm-convert--reshape-list
                    (nl-llm-convert--flatten-list data)
                    (list 1 d-inner 1 d-conv)))))
     ((string-suffix-p ".A_log" name)
      (cons name
            (mapcar (lambda (value)
                      (list (nl-llm-convert--float32 (exp value))))
                    (nl-llm-convert--flatten-list data))))
     ((string-suffix-p ".dt_bias" name)
      (cons (concat (substring name 0 (- (length name) (length ".dt_bias")))
                    ".dt_proj.bias") data))
     ((string-suffix-p ".attention.f_proj.weight" name)
      (unless (integerp block-id) (error "AssertionError"))
      (when (nl-llm-convert--python-truthy-p full-attention)
        (error "ValueError: unexpected f_proj on full-attention layer %d" block-id))
      (cons (concat (nl-llm-convert--format-tensor-template
                     (cdr (assoc-string "SSM_F_A" nl-llm-convert--tensor-names)) block-id)
                    ".weight") data))
     ((string-suffix-p ".attention.g_proj.weight" name)
      (unless (integerp block-id) (error "AssertionError"))
      (cons (concat (nl-llm-convert--format-tensor-template
                     (cdr (assoc-string (if (nl-llm-convert--python-truthy-p full-attention)
                                            "ATTN_GATE" "SSM_G_A")
                                        nl-llm-convert--tensor-names)) block-id)
                    ".weight") data))
     (t (cons name data)))))

(defun nl-llm-convert-bailingmoe3-kv-b-proj (data block-id n-head v-head-dim qk-nope-head-dim)
  "Split b13726 BailingMoeV3 `kv_b_proj' DATA into K and V tensors.
Return two tensor-name/data pairs, with K transposed from
`[heads, qk-nope, input]' to `[heads, input, qk-nope]'."
  (let* ((shape (nl-llm-convert--nested-shape data))
         (expected (* n-head (+ v-head-dim qk-nope-head-dim))))
    (unless (and (integerp block-id) (= (car shape) expected))
      (error "AssertionError"))
    (let* ((input-dim (car (last shape)))
           (kv (nl-llm-convert--reshape-list
                (nl-llm-convert--flatten-list data)
                (list n-head (+ v-head-dim qk-nope-head-dim) input-dim)))
           (k (mapcar (lambda (head)
                        (cl-loop for input-index below input-dim
                                 collect (cl-loop for row below qk-nope-head-dim
                                                  collect (nth input-index (nth row head)))))
                      kv))
           (v (mapcar (lambda (head) (nthcdr qk-nope-head-dim head)) kv))
           (k-name (concat (nl-llm-convert--format-tensor-template
                            (cdr (assoc-string "ATTN_K_B" nl-llm-convert--tensor-names)) block-id)
                           ".weight"))
           (v-name (concat (nl-llm-convert--format-tensor-template
                            (cdr (assoc-string "ATTN_V_B" nl-llm-convert--tensor-names)) block-id)
                           ".weight")))
      (list (cons k-name k) (cons v-name v)))))

(defun nl-llm-convert-bailingmoe3-expert-step (state data name block-id block-count n-experts)
  "Apply one b13726 BailingMoeV3 expert input using mutable STATE.
Cache expert tensors until all three projections for every expert arrive;
then return the down, gate, and up projections stacked in source order.
Return nil while an expert set is incomplete."
  (if (not (string-match-p "\\.mlp\\.experts\\." name))
      (list (cons name data))
    (unless (and (integerp block-id) (>= block-id 0) (< block-id block-count))
      (error "IndexError: list index out of range"))
    (let* ((bucket (or (gethash block-id state)
                       (let ((new (make-hash-table :test 'equal)))
                         (puthash block-id new state) new))))
      (puthash name data bucket)
      (if (< (hash-table-count bucket) (* n-experts 3))
          nil
        (let (outputs)
          (dolist (projection '("down_proj" "gate_proj" "up_proj"))
            (let (tensors)
              (dotimes (expert-id n-experts)
                (let ((expert-name (format "model.layers.%d.mlp.experts.%d.%s.weight"
                                           block-id expert-id projection)))
                  (unless (gethash expert-name bucket)
                    (error "KeyError: '%s'" expert-name))
                  (push (gethash expert-name bucket) tensors)
                  (remhash expert-name bucket)))
              (let* ((tensors (nreverse tensors))
                     (shape (nl-llm-convert--nested-shape (car tensors)))
                     (merged (nl-llm-convert--reshape-list
                              (apply #'append (mapcar #'nl-llm-convert--flatten-list tensors))
                              (cons n-experts shape)))
                     (merged-name (format "model.layers.%d.mlp.experts.%s.weight"
                                          block-id projection)))
                (push (cons merged-name merged) outputs))))
          (nreverse outputs))))))

(defun nl-llm-convert-bailingmoe3-prepare-tensors (expert-names)
  "Apply b13726 BailingMoeV3Model.prepare_tensors to EXPERT-NAMES.
Signal the source's unprocessed expert error when EXPERT-NAMES is nonempty."
  (let ((names (apply #'append expert-names)))
    (when names
      (error "ValueError: Unprocessed experts: [%s]"
             (mapconcat #'nl-llm-convert--python-repr names ", ")))))

(defun nl-llm-convert-gguf-naming-convention (model-name base-name finetune version
                                                         size-label output-type model-type)
  "Return the b13726 GGUF filename stem for the supplied naming fields."
  (let* ((present (lambda (value) (and value (not (eq value :null)))))
         (name (cond ((funcall present base-name) base-name)
                     ((funcall present model-name) model-name)
                     (t "ggml-model")))
         (name (replace-regexp-in-string "/" "-"
                                         (replace-regexp-in-string " " "-" (string-trim name) t t) t t))
         (part (lambda (value upper)
                 (if (funcall present value)
                     (let ((formatted (replace-regexp-in-string
                                       " " "-" (string-trim value) t t)))
                       (concat "-" (if upper (upcase formatted) formatted)))
                   "")))
         (parameters (if (funcall present size-label) (concat "-" size-label) "")))
    (concat name parameters (funcall part finetune nil) (funcall part version nil)
            (funcall part output-type t) (funcall part model-type nil))))

(defun nl-llm-convert-bailingmoe3-mtp-output-path (fname-out from-dir mtp-only
                                                             ftype-name model-name base-name
                                                             finetune version parent)
  "Apply b13726 BailingMoeV3Model.prepare_metadata MTP filename handling."
  (if (not (and (nl-llm-convert--python-truthy-p mtp-only)
                (nl-llm-convert--python-truthy-p from-dir)))
      fname-out
    (let* ((parent (if (or (null parent) (equal parent "")) ""
                     (directory-file-name parent)))
           (separator (string-match "_" ftype-name))
           (output-type (if separator (substring ftype-name (1+ separator)) ""))
           (stem (nl-llm-convert-gguf-naming-convention
                  model-name base-name finetune version nil output-type nil)))
      (concat (cond ((equal parent "") "")
                    ((equal parent "/") "/")
                    (t (concat parent "/")))
              "mtp-" stem ".gguf"))))

(defun nl-llm-convert-bailingmoe3-index-tensors (hparams parent-result)
  "Return b13726 BailingMoeV3 index state and delegated parent result.
The first element is the class's `_main_layers' value; the second is the
result returned by the parent index operation for REMOTE-HF-MODEL-ID."
  (list (gethash "num_hidden_layers" hparams) parent-result))

(defun nl-llm-convert-bailingmoe3-vocab-operations ()
  "Return the b13726 BailingMoeV3Model.set_vocab operation."
  (list (list 'set_vocab_gpt2)))

(defun nl-llm-convert-bailingmoe3vl-text-filter-name (name main-layers no-mtp mtp-only)
  "Apply b13726 BailingMoeV3VLModel.filter_tensors text-side behavior.
Drop top-level `linear_proj' tensors, then delegate all other names to the
BailingMoeV3 parent filter."
  (unless (string-prefix-p "linear_proj" name)
    (nl-llm-convert-bailingmoe3-filter-name name main-layers no-mtp mtp-only)))

(defun nl-llm-convert-model-module (architecture &optional mmproj)
  "Return the b13726 conversion module for ARCHITECTURE.
When MMPROJ is non-nil, consult the MMPROJ_MODEL_MAP; otherwise use
TEXT_MODEL_MAP. Signal the same unsupported architecture message as
`conversion.get_model_class'."
  (let ((module (cdr (assoc architecture
                            (if (and mmproj (not (eq mmproj :false)))
                                nl-llm-convert--mmproj-model-modules
                              nl-llm-convert--text-model-modules)))))
    (or module
        (error "Architecture %s not supported!"
               (nl-llm-convert--python-repr architecture)))))

(defun nl-llm-convert-add-prefix-to-filename (path prefix)
  "Return PATH with PREFIX inserted before its final stem, as b13726 does."
  (let* ((absolute (string-prefix-p "/" path))
         (parts (cl-remove-if (lambda (part) (or (equal part "") (equal part ".")))
                              (split-string path "/")))
         (name (car (last parts)))
         (dot (cl-position ?. name :from-end t))
         (suffix (if (and dot (> dot 0) (< dot (1- (length name))))
                     (substring name dot) ""))
         (stem (if (equal suffix "") name (substring name 0 dot)))
         (directory-parts (butlast parts)))
    (unless name
      (error "PosixPath('%s') has an empty name" path))
    (concat (if absolute "/" "")
            (if directory-parts
                (concat (mapconcat #'identity directory-parts "/") "/") "")
            prefix stem suffix)))

(defun nl-llm-convert--python-truthy-p (value)
  "Return whether VALUE is truthy under Python container/scalar rules."
  (not (or (null value) (eq value :null) (eq value :false)
           (and (numberp value) (= value 0)) (equal value "")
           (and (hash-table-p value) (= (hash-table-count value) 0))
           (and (vectorp value) (not (stringp value)) (= (length value) 0)))))

(defun nl-llm-convert-text-gguf-operations (hparams block-count rope-parameters file-type)
  "Return b13726 TextModel.set_gguf_parameters writer operations.
Each result is a list whose first item is the writer method name and remaining
items are its arguments. FILE-TYPE is the enum name such as `MOSTLY_F16'."
  (let ((operations nil) (missing (make-symbol "missing")))
    (cl-labels ((emit (name &rest args) (push (cons name args) operations))
                (first-hparam (keys)
                  (let ((value (nl-llm-convert-find-hparam hparams keys t)))
                    (unless (eq value :null) value)))
                (field (key)
                  (let ((value (gethash key hparams missing)))
                    (unless (or (eq value missing) (eq value :null)) value))))
      (emit 'add_block_count block-count)
      (let ((value (first-hparam '("max_position_embeddings" "n_ctx" "n_positions"
                                   "max_length" "max_sequence_length" "model_max_length"))))
        (when value (emit 'add_context_length value)))
      (let ((value (first-hparam '("hidden_size" "n_embd" "dim"))))
        (when value (emit 'add_embedding_length value)))
      (let ((value (first-hparam '("prefix_dense_intermediate_size" "dense_intermediate_size"
                                   "intermediate_size" "n_inner" "hidden_dim"))))
        (when value (emit 'add_feed_forward_length value)))
      (let ((value (first-hparam '("num_attention_heads" "n_head" "n_heads"))))
        (when value (emit 'add_head_count value)))
      (let ((value (first-hparam '("num_key_value_heads" "n_kv_heads"))))
        (when value (emit 'add_head_count_kv value)))
      (when (or (eq (gethash "is_causal" hparams) :false)
                (eq (gethash "use_bidirectional_attention" hparams) t))
        (emit 'add_causal_attention :false))
      (let* ((rope-params (gethash "full_attention" rope-parameters rope-parameters))
             (rope-type (gethash "rope_type" rope-params))
             (factor (gethash "factor" rope-params)))
        (when (and rope-type (not (eq rope-type :null)))
          (cond
           ((and (equal rope-type "linear") (not (eq factor nil)) (not (eq factor :null)))
            (emit 'add_rope_scaling_type "LINEAR")
            (emit 'add_rope_scaling_factor factor))
           ((and (equal rope-type "yarn") (not (eq factor nil)) (not (eq factor :null)))
            (emit 'add_rope_scaling_type "YARN")
            (emit 'add_rope_scaling_factor factor)
            (let ((original (gethash "original_max_position_embeddings" rope-params missing)))
              (when (eq original missing)
                (error "%soriginal_max_position_embeddings%s"
                       (string 39) (string 39)))
              (emit 'add_rope_scaling_orig_ctx_len original))
            (dolist (mapping '(("truncate" . add_rope_scaling_yarn_truncate)
                               ("extrapolation_factor" . add_rope_scaling_yarn_ext_factor)))
              (let ((value (gethash (car mapping) rope-params missing)))
                (unless (or (eq value missing) (eq value :null))
                  (emit (cdr mapping) value))))
            (let ((value (gethash "attention_factor"
                                  rope-params
                                  (gethash "attn_factor" rope-params missing))))
              (unless (or (eq value missing) (eq value :null))
                (emit 'add_rope_scaling_yarn_attn_factor value)))
            (dolist (mapping '(("beta_fast" . add_rope_scaling_yarn_beta_fast)
                               ("beta_slow" . add_rope_scaling_yarn_beta_slow)))
              (let ((value (gethash (car mapping) rope-params missing)))
                (unless (or (eq value missing) (eq value :null))
                  (emit (cdr mapping) value)))))
           ((member rope-type '("su" "longrope"))
            (emit 'add_rope_scaling_type "LONGROPE"))
           ((member (downcase rope-type) '("llama3" "dynamic")) nil)
           (t nil)))
      (let ((mrope (gethash "mrope_section" rope-parameters missing)))
        (unless (eq mrope missing)
          (let ((sections (if (vectorp mrope) (append mrope nil) (copy-sequence mrope))))
            (while (< (length sections) 4) (setq sections (append sections '(0))))
            (emit 'add_rope_dimension_sections (cl-subseq sections 0 4)))))
      (let ((value (gethash "rope_theta" rope-params missing)))
        (unless (or (eq value missing) (eq value :null))
          (emit 'add_rope_freq_base value))))
      (let* ((sliding (gethash "sliding_attention" rope-parameters missing))
             (value (if (eq sliding missing) missing
                      (gethash "rope_theta" sliding missing))))
        (unless (or (eq value missing) (eq value :null))
          (emit 'add_rope_freq_base_swa value)))
      (let ((no-rope (field "no_rope_layers")))
        (when (nl-llm-convert--python-truthy-p no-rope)
          (let ((pattern
                 (if (= (length no-rope) block-count)
                     (mapcar (lambda (value)
                               (if (nl-llm-convert--python-truthy-p value) t :false))
                             no-rope)
                   (let (layers)
                     (dotimes (index block-count)
                       (push (if (not (member index no-rope)) t :false) layers))
                     (nreverse layers)))))
            (emit 'add_rope_pattern pattern))))
      (let ((value (first-hparam '("rms_norm_eps" "norm_eps"))))
        (when value (emit 'add_layer_norm_rms_eps value)))
      (let ((value (first-hparam '("layer_norm_eps" "layer_norm_epsilon" "norm_epsilon"))))
        (when value (emit 'add_layer_norm_eps value)))
      (let ((value (first-hparam '("num_local_experts" "num_experts" "n_routed_experts"))))
        (when value (emit 'add_expert_count value)))
      (let ((value (first-hparam '("num_experts_per_tok" "num_experts_per_token" "top_k_experts"))))
        (when value (emit 'add_expert_used_count value)))
      (let ((value (field "n_group")))
        (when value (emit 'add_expert_group_count value)))
      (let ((value (field "topk_group")))
        (when value (emit 'add_expert_group_used_count value)))
      (let ((value (first-hparam '("score_function" "scoring_func" "score_func"
                                   "moe_router_activation" "moe_router_activation_func"
                                   "expert_selection_fn" "router_score_func"
                                   "router_score_function"))))
        (when value
          (let ((enum (cdr (assoc value '(("sigmoid" . "SIGMOID")
                                          ("softmax" . "SOFTMAX")
                                          ("sqrtsoftplus" . "SQRTSOFTPLUS"))
                                    #'equal))))
            (unless enum
              (error "Unsupported expert score gating function value: %s" value))
            (emit 'add_expert_gating_func enum)))
      (let ((value (field "head_dim")))
        (when value
          (emit 'add_key_length value)
          (emit 'add_value_length value)))
      (emit 'add_file_type file-type))
    (nreverse operations))))

(defun nl-llm-convert-afmoe-gguf-operations (hparams)
  "Return the extra writer calls from b13726 AfmoeModel.set_gguf_parameters.
HParams is the model configuration hash table.  The inherited Llama calls are
intentionally not included."
  (let ((operations nil))
    (dolist (entry '(("num_shared_experts" . add_expert_shared_count)
                     ("moe_intermediate_size" . add_expert_feed_forward_length)
                     ("num_dense_layers" . add_leading_dense_block_count)
                     ("route_norm" . add_expert_weights_norm)
                     ("route_scale" . add_expert_weights_scale)
                     ("sliding_window" . add_sliding_window)))
      (let ((value (gethash (car entry) hparams :missing)))
        (unless (or (eq value :missing) (eq value :null))
          (push (list (cdr entry) value) operations))))
    (nreverse operations)))

(defun nl-llm-convert-aion-gguf-operations (hparams rope-parameters)
  "Return b13726 AionModel.set_gguf_parameters calls after parent calls.
HParams and ROPE-PARAMETERS are hash tables.  Return `(:error MESSAGE)' for
the two explicit validation failures in the reference method."
  (let ((layer-types (gethash "layer_types" hparams)))
    (cond
     ((cl-some (lambda (layer-type)
                 (not (member layer-type '("full_attention" "sliding_attention"))))
               layer-types)
      (list :error "Unsupported Aion attention layer type"))
     ((not (equal (gethash "rope_type"
                           (gethash "sliding_attention" rope-parameters)
                           "default")
                  "default"))
      (list :error "Aion sliding attention requires unscaled RoPE"))
     (t
      (list :ok
            (list (list 'add_sliding_window (gethash "sliding_window" hparams))
                  (list 'add_sliding_window_pattern
                        (mapcar (lambda (layer-type)
                                  (if (equal layer-type "sliding_attention") t :false))
                                layer-types))))))))

(defun nl-llm-convert-apertus-xielu-step (name value block-id layer-count state)
  "Process one Apertus xIELU tensor event from b13726 modify_tensors.
NAME is the tensor name, VALUE its scalar, BLOCK-ID its layer index, and
LAYER-COUNT the configured number of layers.  STATE is a mutable hash table.
Return a writer operation only when this event completes one parameter array;
return nil for other tensors or incomplete arrays."
  (let ((kind (cl-find-if (lambda (suffix) (string-suffix-p suffix name))
                          '(".act_fn.alpha_n" ".act_fn.alpha_p"
                            ".act_fn.beta" ".act_fn.eps"))))
    (when kind
      (let* ((field (substring kind (length ".act_fn.")))
             (bucket (or (gethash field state)
                         (let ((table (make-hash-table :test 'equal)))
                           (puthash field table state)
                           table))))
        (puthash block-id (float value) bucket)
        (when (= (hash-table-count bucket) layer-count)
          (let ((indexes nil))
            (maphash (lambda (index _stored) (push index indexes)) bucket)
            (setq indexes (sort indexes #'<))
          (let* (
                 (method (intern (concat "add_xielu_" field))))
            (list method (mapcar (lambda (index) (gethash index bucket)) indexes)))))))))

(defun nl-llm-convert-apertus1p5-vocab-size-out (hparams)
  "Return the output-vocabulary writer call from b13726 Apertus1p5Model.
HParams is a hash table.  Return `(:error MESSAGE)' when the reference method
would raise its explicit `ValueError'."
  (let* ((vocab-size (gethash "vocab_size" hparams))
         (output-size (gethash "output_vocab_size" hparams :missing)))
    (when (or (eq output-size :missing) (eq output-size :null))
      (setq output-size vocab-size))
    (if (and (integerp output-size)
             (> output-size 0)
             (<= output-size vocab-size))
        (list :ok (list 'add_vocab_size_out output-size))
      (list :error
            (format "Invalid output vocabulary size %s for input vocabulary size %s"
                    (cond ((eq output-size :null) "None")
                          ((eq output-size :false) "False")
                          ((eq output-size t) "True")
                          ((stringp output-size) output-size)
                          (t (format "%s" output-size)))
                    (if (numberp vocab-size) (format "%s" vocab-size) "None"))))))

(defun nl-llm-convert-apertus1p5-special-token-operations (added-tokens)
  "Return b13726 Apertus1p5Model.set_vocab special-token writer calls.
ADDED-TOKENS is tokenizer.json's list.  Return `(:ok OPERATIONS)' or
`(:error MISSING-CONTENT OPERATIONS)' to preserve the reference's lookup order."
  (let ((ids (make-hash-table :test 'equal))
        (missing (make-symbol "missing"))
        (operations nil))
    (dolist (token added-tokens)
      (puthash (gethash "content" token) (gethash "id" token) ids))
    (let ((eot (gethash "<|assistant_end|>" ids missing)))
      (if (eq eot missing)
          (list :error "<|assistant_end|>" nil)
        (setq operations (list (list 'add_eot_token_id eot)))
        (let ((eom (gethash "<|tools_suffix|>" ids missing)))
          (if (eq eom missing)
              (list :error "<|tools_suffix|>" operations)
            (list :ok
                  (append operations (list (list 'add_eom_token_id eom))))))))))

(defun nl-llm-convert-arctic-gguf-operations (hparams)
  "Return the b13726 ArcticModel.set_gguf_parameters writer calls.
HPARAMS supplies vocab_size, hidden_size, and num_attention_heads."
  (list (list 'add_vocab_size (gethash "vocab_size" hparams))
        (list 'add_rope_dimension_count
              (floor (gethash "hidden_size" hparams)
                     (gethash "num_attention_heads" hparams)))))

(defun nl-llm-convert-pooling-operations (modules pooling-configs
                                                embedding-config hparams)
  "Port b13726 ModelBase._try_set_pooling_type to metadata operations.
MODULES is the parsed `modules.json' array, or nil when absent.
POOLING-CONFIGS maps module paths to their parsed config objects.
EMBEDDING-CONFIG is the parsed optional `embedding_config.json'."
  (let ((pooling-path nil)
        (missing (make-symbol "missing"))
        (operations nil)
        (mode-mapping '(("mean" . MEAN) ("cls" . CLS) ("lasttoken" . LAST))))
    (catch 'nl-llm-convert-pooling-found
      (dolist (module modules)
        (let ((type (gethash "type" module missing)))
          (when (eq type missing) (error "'type'"))
          (when (and (stringp type) (string-suffix-p "Pooling" type))
            (setq pooling-path (gethash "path" module missing))
            (when (eq pooling-path missing) (error "'path'"))
            (throw 'nl-llm-convert-pooling-found t)))))
    (when (and pooling-path (not (eq pooling-path :null)))
      (let ((pooling (if (hash-table-p pooling-configs)
                         (gethash pooling-path pooling-configs missing)
                       missing)))
        (when (eq pooling missing)
          (error "FileNotFoundError: %s/config.json" pooling-path))
        (let ((pooling-type
               (cond ((nl-llm-convert--python-truthy-p
                       (gethash "pooling_mode_mean_tokens" pooling)) 'MEAN)
                     ((nl-llm-convert--python-truthy-p
                       (gethash "pooling_mode_cls_token" pooling)) 'CLS)
                     ((nl-llm-convert--python-truthy-p
                       (gethash "pooling_mode_lasttoken" pooling)) 'LAST)
                     (t (cdr (assoc (gethash "pooling_mode" pooling)
                                    mode-mapping))))))
          (unless pooling-type
            (error "Only MEAN, CLS, and LAST pooling types supported"))
          (push (list 'add_pooling_type pooling-type) operations))))
    (unless (and pooling-path (not (eq pooling-path :null)))
      (when embedding-config
        (let ((pooling (gethash "pooling" embedding-config missing)))
          (cond ((equal pooling "last_token")
                 (push (list 'add_pooling_type 'LAST) operations))
                ((and (not (eq pooling missing)) (not (eq pooling :null)))
                 (error "unsupported embedding_config.json pooling %s"
                        (if (stringp pooling)
                            (nl-llm-convert--python-repr pooling)
                          (nl-llm-convert--python-str pooling))))))))
    (let ((classifier-pooling (gethash "classifier_pooling" hparams)))
      (unless (eq classifier-pooling :null)
        (when classifier-pooling
          (unless (member classifier-pooling '("cls" "mean"))
            (error "Unsupported classifier_pooling: %s"
                   (nl-llm-convert--python-str classifier-pooling)))
          (push (list 'add_classifier_pooling_type
                      (cdr (assoc classifier-pooling mode-mapping)))
                operations))))
    (let ((classifier-activation (gethash "classifier_activation" hparams)))
      (unless (eq classifier-activation :null)
        (when classifier-activation
          (unless (member classifier-activation '("gelu" "silu" "tanh"))
            (error "Unsupported classifier_activation: %s"
                   (nl-llm-convert--python-str classifier-activation)))
          (push (list 'add_classifier_activation classifier-activation)
                operations))))
    (nreverse operations)))

(defun nl-llm-convert-bert-classifier-labels (labels)
  "Port the BertModel.__init__ id2label cleanup for LABELS.
Remove the two-element AutoConfig dummy mapping only when integer key zero
maps to `LABEL_0'; preserve other falsey label values as in Python."
  (when (nl-llm-convert--python-truthy-p labels)
    (let ((length (cond ((hash-table-p labels) (hash-table-count labels))
                        ((sequencep labels) (length labels))
                        (t (error "object of type '%s' has no len()"
                                  (type-of labels))))))
      (when (= length 2)
        (let ((first (cond ((hash-table-p labels)
                            (gethash 0 labels :missing))
                           ((consp labels) (car labels))
                           ((and (vectorp labels) (> (length labels) 0))
                            (aref labels 0))
                           ((stringp labels) (aref labels 0))
                           (t :missing))))
          (when (eq first :missing) (error "0"))
          (when (equal first "LABEL_0")
            (setq labels nil))))))
  labels)

(defun nl-llm-convert-bert-gguf-operations (labels pooling-operations)
  "Return BertModel.set_gguf_parameters calls for LABELS and POOLING-OPERATIONS.
LABELS is a hash table or ordered association list.  Sorted classifier label
values follow Python key ordering, including mixed int/str comparison errors."
  (let ((operations (list (list 'add_causal_attention :false)))
        (entries nil))
    (if (hash-table-p labels)
        (maphash (lambda (key value) (push (cons key value) entries)) labels)
      (setq entries (copy-sequence labels)))
    (setq operations (append operations pooling-operations))
    (when (nl-llm-convert--python-truthy-p labels)
      (let* ((keys (mapcar #'car entries))
             (sorted
              (sort keys
                    (lambda (left right)
                      (cond ((and (numberp left) (numberp right)) (< left right))
                            ((and (stringp left) (stringp right))
                             (string< left right))
                            (t
                             (signal 'error
                                     (list
                                      (format "'<' not supported between instances of '%s' and '%s'"
                                              (if (stringp left) "str" "int")
                                              (if (stringp right) "str" "int")))))))))
             (values (mapcar (lambda (key)
                               (cdr (or (assoc key entries)
                                        (cons key (gethash key labels)))))
                             sorted)))
        (setq operations
              (append operations (list (list 'add_classifier_output_labels values))))))
    operations))

(defun nl-llm-convert-afmoe-filter-tensor-name (name)
  "Apply the b13726 AfmoeModel, LlamaModel, and ModelBase filter chain to NAME."
  (let ((case-fold-search nil) (result name))
    (when (string-suffix-p ".expert_bias" result)
      (setq result (replace-regexp-in-string
                    (regexp-quote ".expert_bias") ".expert_bias.bias"
                    result t t)))
    (when (string-match-p "text_model\\." result)
      (setq result (replace-regexp-in-string "text_model\\." "" result t)))
    (when (string-suffix-p "e_score_correction_bias" result)
      (setq result (replace-regexp-in-string
                    "e_score_correction_bias" "e_score_correction.bias"
                    result t t)))
    (when (string-match-p "language_model\\." result)
      (setq result (replace-regexp-in-string "language_model\\." "" result t)))
    result))

(defun nl-llm-convert-afmoe-modify-step
    (state data name block-id block-count n-experts parent-transform)
  "Apply one b13726 AfmoeModel.modify_tensors input using mutable STATE.

Cache merged expert projections until all experts' gate, up, and down weights
for a block are present. PARENT-TRANSFORM processes each completed merged
tensor and receives NAME, DATA, and BLOCK-ID."
  (if (not (string-match-p "mlp\\.experts" name))
      (funcall parent-transform name data block-id)
    (unless (and (integerp block-id) (>= block-id 0) (< block-id block-count))
      (error "IndexError: list index out of range"))
    (let ((bucket (or (gethash block-id state)
                      (let ((new (make-hash-table :test 'equal)))
                        (puthash block-id new state) new))))
      (puthash name data bucket)
      (if (< (hash-table-count bucket) (* n-experts 3))
          nil
        (let (outputs)
          (dolist (projection '("gate_proj" "up_proj" "down_proj"))
            (let (tensors)
              (dotimes (expert-id n-experts)
                (let ((expert-name
                       (format "model.layers.%d.mlp.experts.%d.%s.weight"
                               block-id expert-id projection)))
                  (unless (gethash expert-name bucket)
                    (error "KeyError: '%s'" expert-name))
                  (push (gethash expert-name bucket) tensors)
                  (remhash expert-name bucket)))
              (let* ((tensors (nreverse tensors))
                     (shape (nl-llm-convert--nested-shape (car tensors)))
                     (merged (nl-llm-convert--reshape-list
                              (apply #'append
                                     (mapcar #'nl-llm-convert--flatten-list tensors))
                              (cons n-experts shape)))
                     (merged-name
                      (format "model.layers.%d.mlp.experts.%s.weight"
                              block-id projection)))
                (setq outputs
                      (append outputs
                              (funcall parent-transform merged-name merged block-id))))))
          outputs)))))

(cl-defun nl-llm-convert-bert-vocab-operations
    (tokens token-types pre-tokenizer
            &optional (type-vocab-size nil type-vocab-size-p))
  "Return b13726 BertModel.set_vocab operations for TOKENS and TOKEN-TYPES.
TOKENS and TOKEN-TYPES are ordered sequences from `get_vocab_base'.  Apply
the BERT phantom-space mapping and retain the writer call order."
  (unless (= (length tokens) (length token-types))
    (signal 'error (list "")))
  (let ((phantom
         (cl-mapcar (lambda (token type)
                   (cond ((eql type 3) token)
                         ((and (stringp token) (string-prefix-p "##" token))
                          (substring token 2))
                         ((stringp token) (concat "▁" token))
                         (t (error "BERT vocabulary token must be a string"))))
                 tokens token-types)))
    (list (list 'add_token_type_count
                (if type-vocab-size-p type-vocab-size 1))
          (list 'add_tokenizer_model "bert")
          (list 'add_tokenizer_pre pre-tokenizer)
          (list 'add_token_list phantom)
          (list 'add_token_types token-types)
          (list 'add_special_vocab (length tokens)))))

(defun nl-llm-convert-bert-xlmr-tokenizer-init (hparams)
  "Apply b13726 BertModel._xlmroberta_tokenizer_init to HPARAMS.
Return the resulting `_position_offset' value.  The configuration hash is
mutated when `max_position_embeddings' is present, matching the Python model."
  (let ((pad (gethash "pad_token_id" hparams)))
    (if (or (null pad) (eq pad :null))
        nil
      (unless (or (numberp pad) (eq pad t) (eq pad :true) (eq pad :false))
        (error "unsupported operand type(s) for +: 'int' and '%s'"
               (cond ((stringp pad) "str")
                     ((or (eq pad :false) (eq pad :true) (eq pad t)) "bool")
                     ((or (consp pad) (and (vectorp pad) (not (stringp pad)))) "list")
                     ((hash-table-p pad) "dict") (t "NoneType"))))
      (let ((offset (+ 1 (cond ((or (eq pad :true) (eq pad t)) 1)
                               ((eq pad :false) 0)
                               (t pad)))))
        (unless (eq (gethash "max_position_embeddings" hparams :missing) :missing)
          (let ((maximum (gethash "max_position_embeddings" hparams)))
            (unless (or (numberp maximum) (eq maximum :true) (eq maximum :false)
                        (eq maximum t))
              (error "unsupported operand type(s) for -=: '%s' and 'int'"
                     (cond ((stringp maximum) "str")
                           ((or (eq maximum :false) (eq maximum :true)
                                (eq maximum t)) "bool")
                           ((or (consp maximum)
                                (and (vectorp maximum) (not (stringp maximum)))) "list")
                           ((hash-table-p maximum) "dict") (t "NoneType"))))
            (puthash "max_position_embeddings"
                     (- (cond ((or (eq maximum :true) (eq maximum t)) 1)
                              ((eq maximum :false) 0)
                              (t maximum))
                        offset) hparams)))
        offset))))

(defun nl-llm-convert-beam-gguf-operations (hparams dense-leading-count)
  "Return b13726 BeamModel.set_gguf_parameters calls after parent calls.
HPARAMS is the model configuration and DENSE-LEADING-COUNT is the value
validated and stored by BeamModel.__init__."
  (let* ((layer-types (gethash "layer_types" hparams))
         (norm (gethash "norm_topk_prob" hparams :missing))
         (softcap (gethash "final_logit_softcapping" hparams :missing)))
    (append
     (list (list 'add_rope_dimension_count (gethash "head_dim" hparams))
           (list 'add_sliding_window (gethash "sliding_window" hparams))
           (list 'add_sliding_window_pattern
                 (mapcar (lambda (type)
                           (if (equal type "sliding_attention") t :false))
                         layer-types))
           (list 'add_attn_temperature_scale 0.1)
           (list 'add_attn_temperature_length 2048)
           (list 'add_leading_dense_block_count dense-leading-count)
           (list 'add_expert_feed_forward_length
                 (gethash "moe_intermediate_size" hparams))
           (list 'add_expert_gating_func 2)
           (list 'add_expert_weights_norm
                 (if (eq norm :missing) t
                   (if (nl-llm-convert--python-truthy-p norm) t :false)))
           (list 'add_expert_weights_scale
                 (float (gethash "routed_scaling_factor" hparams))))
     (unless (or (eq softcap :missing) (eq softcap :null))
       (list (list 'add_final_logit_softcapping (float softcap)))))))

(defun nl-llm-convert-beam-filter-tensor-name (name)
  "Apply b13726 BeamModel, TextModel, and ModelBase filters to NAME."
  (let ((rewritten
         (if (string-suffix-p ".self_attn.gate_bias" name)
             (replace-regexp-in-string
              (regexp-quote ".self_attn.gate_bias")
              ".self_attn.gate_proj.bias" name t t)
           name)))
    (nl-llm-convert-filter-text-tensor-name rewritten)))

(defun nl-llm-convert--python-tuple-repr (items)
  "Format numeric ITEMS as a Python tuple literal."
  (concat "(" (mapconcat (lambda (item) (format "%s" item)) items ", ")
          (if (= (length items) 1) "," "") ")"))

(defun nl-llm-convert-beam-validate-tensor-shape (name shape block-id
                                                       dense-leading-count hparams)
  "Run the shape and dense-expert checks at the start of Beam modify_tensors.
NAME, SHAPE, BLOCK-ID, DENSE-LEADING-COUNT, and HPARAMS follow the source
method.  Return nil when the checks pass; signal the reference assertion or
ValueError message when they fail."
  (let* ((n-heads (gethash "num_attention_heads" hparams))
         (head-dim (gethash "head_dim" hparams))
         (hidden-size (gethash "hidden_size" hparams))
         (n-experts (gethash "num_experts" hparams))
         (shape-text (nl-llm-convert--python-tuple-repr shape))
         (expected nil)
         (message nil))
    (cond
     ((string-suffix-p ".self_attn.gate_proj.bias" name)
      (setq expected (list n-heads))
      (unless (equal shape expected)
        (setq message (format "%s: one gate bias per head expected, got %s"
                              name shape-text))))
     ((string-suffix-p ".self_attn.gate_proj.weight" name)
      (setq expected (list (* n-heads head-dim) hidden-size))
      (unless (equal shape expected)
        (setq message (format "%s: %s" name shape-text))))
     ((string-suffix-p ".mlp.gate.e_score_correction.bias" name)
      (setq expected (list n-experts))
      (unless (equal shape expected)
        (setq message (format "%s: %s" name shape-text))))
     ((or (string-suffix-p ".self_attn.q_norm.weight" name)
          (string-suffix-p ".self_attn.k_norm.weight" name))
      (setq expected (list head-dim))
      (unless (equal shape expected)
        (setq message (format "%s: per-head q/k norm expected, got %s"
                              name shape-text)))))
    (when message (error "%s" message))
    (when (and block-id (< block-id dense-leading-count)
               (string-match-p "\\.mlp\\.experts\\." name))
      (error "Beam: expert tensor %s in a dense layer" name))
    nil))

(defun nl-llm-convert-beam-expert-step (name data block-id expert-count state)
  "Process one Beam expert tensor using b13726 modify_tensors state rules.
STATE is a mutable hash table keyed by (BLOCK-ID . PROJECTION).  Return nil
while a bucket is incomplete, or the base modify_tensors pair
(MERGED-NAME DATA) when it fills."
  (when (string-match-p "\\.mlp\\.experts\\." name)
    (unless block-id (error ""))
    (let* ((parts (split-string name "\\."))
           (expert-pos (cl-position "experts" parts :test #'equal))
           (expert-text (and expert-pos (nth (1+ expert-pos) parts)))
           (projection (and expert-pos (nth (+ expert-pos 2) parts)))
           (expert-ascii (and expert-text
                              (nl-llm-convert--python-int-text expert-text)))
           (expert-id (and expert-ascii (string-to-number expert-ascii))))
      (unless expert-id
        (error "invalid literal for int() with base 10: %s"
               (nl-llm-convert--python-repr (or expert-text ""))))
      (unless (member projection '("gate_proj" "up_proj" "down_proj"))
        (error "Beam: unexpected expert tensor %s" name))
      (let* ((key (cons block-id projection))
             (bucket (or (gethash key state)
                         (let ((table (make-hash-table :test 'eql)))
                           (puthash key table state)
                           table))))
        (unless (eq (gethash expert-id bucket :missing) :missing)
          (error "Beam: duplicate expert tensor %s" name))
        (puthash expert-id data bucket)
        (when (>= (hash-table-count bucket) expert-count)
          (when (<= expert-count 0)
            (error "stack expects a non-empty TensorList"))
          (let (stacked)
            (dotimes (id expert-count)
              (let ((value (gethash id bucket :missing)))
                (when (eq value :missing)
                  (error "%d" id))
                (push value stacked)))
            (remhash key state)
            (list (format "model.layers.%d.mlp.experts.%s.weight"
                          block-id projection)
                  (vconcat (nreverse stacked)))))))))

(defun nl-llm-convert-beam-check-unprocessed-experts (state)
  "Raise the b13726 Beam `prepare_tensors' error for nonempty STATE.
STATE maps (BLOCK-ID . PROJECTION) keys to per-expert hash tables."
  (when (> (hash-table-count state) 0)
    (let (missing)
      (maphash (lambda (key experts)
                 (push (format "layer %s %s (%d experts)"
                               (car key) (cdr key) (hash-table-count experts))
                       missing))
               state)
      (setq missing (sort missing #'string<))
      (error "Beam: unprocessed experts: [%s]"
             (mapconcat #'nl-llm-convert--python-repr missing ", ")))))

(defun nl-llm-convert-beam-initial-state (hparams rope-parameters)
  "Return BeamModel.__init__ state for HPARAMS and normalized ROPE-PARAMETERS.
The result is a plist containing the mirrored rope dictionaries and leading
dense layer count. Raise b13726 Beam validation messages for invalid inputs."
  (let ((rope (gethash "rope_parameters" hparams))
        (missing (make-symbol "missing")))
    (unless (nl-llm-convert--python-truthy-p rope)
      (setq rope (make-hash-table :test 'equal)))
    (let ((full (gethash "full_attention" rope missing)))
      (when (and (not (eq full missing)) (not (eq full :null)))
        (error "Beam: expected NoPE full-attention layers (rope_parameters.full_attention = null)")))
    (let ((swa-rope
           (if (not (eq (gethash "sliding_attention" rope missing) missing))
               (let ((value (gethash "sliding_attention" rope)))
                 (if (nl-llm-convert--python-truthy-p value) value
                   (make-hash-table :test 'equal)))
             (let ((result (make-hash-table :test 'equal)))
               (when (hash-table-p rope-parameters)
                 (maphash (lambda (key value)
                            (unless (member key '("sliding_attention"
                                                  "full_attention" "type"))
                              (puthash key value result)))
                          rope-parameters)
                 (let ((sliding (gethash "sliding_attention" rope-parameters)))
                   (when (hash-table-p sliding)
                     (maphash (lambda (key value) (puthash key value result))
                              sliding))))
               result))))
      (let ((rope-type (gethash "rope_type" swa-rope "default")))
        (unless (equal rope-type "default")
          (error "Beam: unsupported sliding-attention rope type %s"
                 (if (stringp rope-type)
                     (nl-llm-convert--python-repr rope-type)
                   (format "%s" rope-type)))))
      (let ((normalized (make-hash-table :test 'equal)))
        (when (hash-table-p swa-rope)
          (maphash (lambda (key value)
                     (unless (and (equal key "rope_type")
                                  (equal value "default"))
                       (puthash key value normalized)))
                   swa-rope))
        (let* ((layer-types (gethash "layer_types" hparams))
               (mlp-types (gethash "mlp_layer_types" hparams))
               (n-layer (gethash "num_hidden_layers" hparams))
               (n-dense 0))
          (unless (and (sequencep layer-types) (sequencep mlp-types)
                       (integerp n-layer)
                       (= (length layer-types) n-layer)
                       (= (length mlp-types) n-layer))
            (error "Beam: layer_types / mlp_layer_types must have num_hidden_layers entries"))
          (unless (cl-every (lambda (type)
                              (member type '("sliding_attention" "full_attention")))
                            layer-types)
            (error "Beam: unknown layer type in [%s]"
                   (mapconcat #'nl-llm-convert--python-repr layer-types ", ")))
          (unless (member "sliding_attention" layer-types)
            (error "Beam: expected at least one sliding_attention layer"))
          (while (and (< n-dense n-layer)
                      (equal (nth n-dense mlp-types) "dense"))
            (setq n-dense (1+ n-dense)))
          (unless (cl-every (lambda (type) (equal type "sparse"))
                            (nthcdr n-dense mlp-types))
            (error "Beam: llama.cpp supports dense MLP layers only as a leading block"))
          (when (nl-llm-convert--python-truthy-p
                 (gethash "attention_bias" hparams))
            (error "Beam: attention_bias=True is not supported"))
          (let ((beam-rope (make-hash-table :test 'equal)))
            (puthash "sliding_attention" (copy-hash-table normalized) beam-rope)
            (puthash "full_attention" (copy-hash-table normalized) beam-rope)
            (list :rope-parameters beam-rope :dense-leading-count n-dense)))))))

(defun nl-llm-convert-beam-return-token-operation (return-id tokenizer-present)
  "Return the Beam `set_vocab' EOT writer call for RETURN-ID, or nil.
Signal the `assert tok is not None' failure when TOKENIZER-PRESENT is nil.
Match Python's `isinstance(ret_id, int) and ret_id >= 0', including bools."
  (unless tokenizer-present (error ""))
  (when (or (and (integerp return-id) (>= return-id 0))
            (memq return-id '(t :true :false)))
    (list 'add_eot_token_id (if (eq return-id :true) t return-id))))

(defun nl-llm-convert-beam-modify-tensor-step
    (name data shape block-id dense-leading-count hparams expert-count state
          parent-transform)
  "Apply Beam `modify_tensors' checks and expert accumulation for one tensor.
PARENT-TRANSFORM is the base class's name/data mapping function; it receives
NAME, DATA, and BLOCK-ID and returns its output sequence.  STATE persists across
calls as the per-model expert accumulator."
  (nl-llm-convert-beam-validate-tensor-shape
   name shape block-id dense-leading-count hparams)
  (if (string-match-p "\\.mlp\\.experts\\." name)
      (let ((merged (nl-llm-convert-beam-expert-step
                     name data block-id expert-count state)))
        (when merged
          (funcall parent-transform (car merged) (cadr merged) block-id)))
    (funcall parent-transform name data block-id)))

(defun nl-llm-convert--object-get (object key &optional default)
  "Read KEY from JSON OBJECT represented by a hash table or association list."
  (if (hash-table-p object)
      (gethash key object default)
    (let* ((entries (reverse object))
           (entry (or (assoc key entries) (assoc (intern key) entries))))
      (if entry (cdr entry) default))))

(defun nl-llm-convert-arctic-added-token-overlays (decoder config vocab-size)
  "Return b13726 ArcticModel.set_vocab overlays from DECODER and CONFIG.
Each result is (ID CONTENT TYPE SCORE), with negative IDs normalized like
Python list indices and IDs at or above VOCAB-SIZE ignored.  DECODER may be a
hash table or an insertion-ordered association list; use the latter to retain
Python's last-write behavior when differently-spelled integer keys collide."
  (let ((by-index (make-hash-table :test 'eql))
        (missing (make-symbol "missing")))
    (cl-labels ((process (id-text token-json)
       (when (symbolp id-text) (setq id-text (symbol-name id-text)))
       (let* ((ascii-id (nl-llm-convert--python-int-text id-text))
              (id (and ascii-id (string-to-number ascii-id))))
         (unless id
           (error "invalid literal for int() with base 10: %s"
                  (nl-llm-convert--python-repr id-text)))
         (unless (>= id vocab-size)
           (let* ((index (if (< id 0) (+ vocab-size id) id))
                  (content (nl-llm-convert--object-get token-json "content" missing))
                  (special (nl-llm-convert--python-truthy-p
                            (nl-llm-convert--object-get token-json "special")))
                  (unk (nl-llm-convert--object-get config "unk_token" missing))
                  (type nil)
                  (score (if special 0.0 -10000.0)))
             (when (eq content missing)
               (error "KeyError: %s" (nl-llm-convert--python-repr "content")))
             (when (and special (eq unk missing))
               (error "KeyError: %s" (nl-llm-convert--python-repr "unk_token")))
             (setq type (if special (if (equal content unk) 2 3) 4))
             (when (< index 0)
               (error "list assignment index out of range"))
             (puthash index (list index content type score) by-index))))))
      (if (hash-table-p decoder)
          (maphash #'process decoder)
        (dolist (entry decoder) (process (car entry) (cdr entry))))
      (let (overlays)
        (maphash (lambda (_index overlay) (push overlay overlays)) by-index)
        (sort overlays (lambda (left right) (< (car left) (car right))))))))

(defun nl-llm-convert-model-part-names (directory prefix suffix)
  "Return sorted entries in DIRECTORY matching PREFIX and SUFFIX.

This follows b13726 `ModelBase.get_model_part_names'; matching directories
are included because that method only examines names."
  (sort (cl-remove-if-not
         (lambda (name)
           (and (not (member name '("." "..")))
                (string-prefix-p prefix name)
                (string-suffix-p suffix name)))
         (directory-files directory nil))
        #'string<))

(cl-defstruct (nl-llm-convert-index
               (:constructor nl-llm-convert-index--make))
  "Deferred descriptors and source-name map from one local HF checkpoint."
  tensors source-names backend order)

(cl-defstruct (nl-llm-convert-tensor-map
               (:constructor nl-llm-convert-tensor-map--make))
  "Architecture-specific source and GGUF tensor-name lookup table."
  mapping)

(defun nl-llm-convert--format-tensor-template (template block-id)
  "Replace b13726's {bid} placeholder in TEMPLATE with BLOCK-ID."
  (replace-regexp-in-string "{bid}" (number-to-string block-id)
                            template t t))

(defun nl-llm-convert-build-tensor-map (architecture block-count)
  "Build b13726's TensorNameMap for ARCHITECTURE and BLOCK-COUNT."
  (let* ((arch (if (symbolp architecture) (symbol-name architecture) architecture))
         (supported (cdr (assoc-string arch nl-llm-convert--model-tensors)))
         (mapping (make-hash-table :test 'equal))
         (block-mappings (copy-tree nl-llm-convert--tensor-block-mappings))
         (specific (cdr (assoc-string arch
                                      nl-llm-convert--tensor-arch-block-mappings))))
    (unless supported (error "Unknown model architecture: %s" arch))
    (dolist (entry specific)
      (let ((old (assoc-string (car entry) block-mappings)))
        (if old (setcdr old (cdr entry))
          (setq block-mappings (append block-mappings (list entry))))))
    (dolist (entry nl-llm-convert--tensor-global-mappings)
      (let* ((tensor (car entry))
             (target (cdr (assoc-string tensor nl-llm-convert--tensor-names))))
        (when (and target (member tensor supported))
          (puthash target (cons tensor target) mapping)
          (dolist (alias (cdr entry))
            (puthash alias (cons tensor target) mapping)))))
    (dotimes (block-id block-count)
      (dolist (entry block-mappings)
        (let* ((tensor (car entry))
               (target-template
                (cdr (assoc-string tensor nl-llm-convert--tensor-names))))
          (when (and target-template (member tensor supported))
            (let ((target (nl-llm-convert--format-tensor-template
                           target-template block-id)))
              (puthash target (cons tensor target) mapping)
              (dolist (alias (cdr entry))
                (puthash (nl-llm-convert--format-tensor-template alias block-id)
                         (cons tensor target) mapping)))))))
    (nl-llm-convert-tensor-map--make :mapping mapping)))

(defun nl-llm-convert-tensor-type-and-name (tensor-map key &optional try-suffixes)
  "Return (TENSOR-TYPE . GGUF-NAME) for KEY in TENSOR-MAP.

If not found directly, TRY-SUFFIXES are removed and restored in order as in
b13726 `TensorNameMap.get_type_and_name'."
  (let* ((mapping (nl-llm-convert-tensor-map-mapping tensor-map))
         (result (gethash key mapping)))
    (or result
        (catch 'found
          (dolist (suffix try-suffixes)
            (when (and (string-suffix-p suffix key)
                       (> (length key) (length suffix)))
              (let ((base (gethash (substring key 0 (- (length key)
                                                       (length suffix)))
                                   mapping)))
                (when base
                  (throw 'found (cons (car base)
                                      (concat (cdr base) suffix)))))))))))

(defun nl-llm-convert-tensor-name (tensor-map key &optional try-suffixes)
  "Return mapped GGUF tensor name for KEY, or nil."
  (cdr (nl-llm-convert-tensor-type-and-name tensor-map key try-suffixes)))

(defun nl-llm-convert-map-tensor-name (tensor-map name &optional try-suffixes)
  "Apply b13726 `ModelBase.map_tensor_name' to NAME and TENSOR-MAP."
  (let ((mapped (nl-llm-convert-tensor-name
                 tensor-map name (or try-suffixes '(".weight" ".bias")))))
    (or mapped
        (error "ValueError: Can not map tensor %s"
               (nl-llm-convert--python-repr name)))))

(defun nl-llm-convert-tensor-type (tensor-map key &optional try-suffixes)
  "Return mapped GGUF tensor type name for KEY, or nil."
  (car (nl-llm-convert-tensor-type-and-name tensor-map key try-suffixes)))

(defun nl-llm-convert-tensor-output-type
    (file-type name dimensions &optional forced-type requires-f32 embedding)
  "Select the b13726 GGML output type for tensor NAME.

FILE-TYPE is a `LlamaFileType' enum name, DIMENSIONS is a shape list or rank.
FORCED-TYPE is nil, t, or an explicit GGML type name.  The final two optional
arguments model the base class's F32 requirement and embedding-name test."
  (let* ((rank (if (numberp dimensions) dimensions (length dimensions)))
         (file-type (if (symbolp file-type) (symbol-name file-type) file-type))
         (choice (cond ((equal file-type "ALL_F32") "F32")
                       ((equal file-type "MOSTLY_F16") "F16")
                       ((equal file-type "MOSTLY_BF16") "BF16")
                       ((equal file-type "MOSTLY_Q8_0") "Q8_0")
                       ((equal file-type "MOSTLY_TQ1_0") "TQ1_0")
                       ((equal file-type "MOSTLY_TQ2_0") "TQ2_0")
                       (t nil))))
    (cond ((or (<= rank 1) (string-suffix-p "_norm.weight" name)) "F32")
          ((and (null forced-type) requires-f32) "F32")
          ((and (null forced-type) embedding
                (member file-type '("MOSTLY_TQ1_0" "MOSTLY_TQ2_0")))
           "F16")
          ((and (stringp forced-type) forced-type) forced-type)
          ((or (null forced-type) (eq forced-type t))
           (or choice (error "Unknown file type: %s" file-type)))
          (t (error "Unsupported forced tensor type: %s" forced-type)))))

(defun nl-llm-convert-quantized-type-fallback (type shape)
  "Return TYPE after b13726's F16 fallback for invalid Q8_0 row shapes."
  (if (and (equal type "Q8_0")
           (consp shape)
           (not (zerop (% (car (last shape)) 32))))
      "F16"
    type))

(defun nl-llm-convert-detect-auto-ftype (file-type tensor-summaries)
  "Apply b13726's auto output-type heuristic.

TENSOR-SUMMARIES is ordered (DTYPE . RANK) pairs such as (\"BF16\" . 2).
Only the first tensor with rank at least two can select BF16 or F16."
  (if (not (equal (if (symbolp file-type) (symbol-name file-type) file-type)
                  "GUESSED"))
      (if (symbolp file-type) (symbol-name file-type) file-type)
    (let ((selected nil))
      (while (and tensor-summaries (not selected))
        (let ((summary (pop tensor-summaries)))
          (when (>= (cdr summary) 2)
            (cond ((equal (car summary) "BF16") (setq selected "MOSTLY_BF16"))
                  ((equal (car summary) "F16") (setq selected "MOSTLY_F16"))
                  (t nil)))))
      (or selected "MOSTLY_F16"))))

(defun nl-llm-convert--python-string-list (strings)
  "Format STRINGS as Python's repr for a list of ordinary strings."
  (concat "[" (mapconcat (lambda (string)
                          (concat (string 39) string (string 39)))
                         strings ", ") "]"))

(defvar nl-llm-convert-hparams-loaders nil
  "Ordered (MATCHER . LOADER) pairs for non-HF checkpoint configs.")

(defun nl-llm-convert-register-hparams-loader (matcher)
  "Return a decorator that registers its loader after MATCHER.

The decorator returns the same loader object, matching b13726
`ModelBase.register_hparams_loader'."
  (lambda (loader)
    (setq nl-llm-convert-hparams-loaders
          (append nl-llm-convert-hparams-loaders (list (cons matcher loader))))
    loader))

(defvar nl-llm-convert-load-all-models-function nil
  "Optional function that registers conversion models and hparams loaders.")

(defun nl-llm-convert-load-hparams-guess (directory &optional load-models)
  "Run model loading, then the first matching hparams loader.

LOAD-MODELS, when non-nil, is called first.  Otherwise call
`nl-llm-convert-load-all-models-function' when configured, matching the
`load_all_models' import side effect in b13726."
  (let ((initializer (or load-models nl-llm-convert-load-all-models-function)))
    (when initializer (funcall initializer)))
  (catch 'nl-llm-convert-loader-result
    (dolist (entry nl-llm-convert-hparams-loaders)
      (when (funcall (car entry) directory)
        (throw 'nl-llm-convert-loader-result
               (funcall (cdr entry) directory))))
    nil))

(defun nl-llm-convert-prepare-qkv-fusion-plan
    (tensor-map model-tensors fuse-qkv has-attn-qkv fp8-as-q8)
  "Return b13726 `prepare_qkv_fusion' decisions for MODEL-TENSORS.

TENSOR-MAP maps source names to (TYPE . GGUF-NAME) pairs.  Each tensor in
MODEL-TENSORS is a plist with :name and :dtype.  The result contains sorted
layer IDs for :weights, :biases, and :fp8-skipped."
  (let ((weights (make-hash-table :test 'eql))
        (biases (make-hash-table :test 'eql))
        (fp8-layers (make-hash-table :test 'eql))
        (fusable-weights nil)
        (fusable-biases nil)
        (fp8-skipped nil)
        (qkv-types '("ATTN_Q" "ATTN_K" "ATTN_V")))
    (when (and fuse-qkv has-attn-qkv)
      (dolist (item model-tensors)
        (let* ((name (plist-get item :name))
               (mapped (nl-llm-convert-tensor-type-and-name
                        tensor-map name '(".weight" ".bias")))
               (tensor-type (car-safe mapped))
               (new-name (cdr-safe mapped)))
          (when (member tensor-type qkv-types)
            (let ((bid (cl-loop for part in (split-string new-name "\\." t)
                                when (string-match-p "\\`[0-9]+\\'" part)
                                return (string-to-number part))))
              (when bid
                (cond
                 ((string-suffix-p ".weight" new-name)
                  (puthash bid (cons tensor-type (gethash bid weights)) weights)
                  (when (and (not fp8-as-q8)
                             (equal (plist-get item :dtype) "float8_e4m3fn"))
                    (puthash bid t fp8-layers)))
                 ((string-suffix-p ".bias" new-name)
                  (puthash bid (cons tensor-type (gethash bid biases)) biases))))))))
      (maphash
       (lambda (bid weight-types)
         (let ((bias-types (gethash bid biases)))
           (when (and (= (length (delete-dups (copy-sequence weight-types))) 3)
                      (cl-every (lambda (type) (member type weight-types)) qkv-types)
                      (or (null bias-types)
                          (and (= (length (delete-dups (copy-sequence bias-types))) 3)
                               (cl-every (lambda (type) (member type bias-types)) qkv-types))))
             (if (gethash bid fp8-layers)
                 (push bid fp8-skipped)
               (push bid fusable-weights)
               (when bias-types (push bid fusable-biases))))))
       weights))
    (list :weights (sort fusable-weights #'<)
          :biases (sort fusable-biases #'<)
          :fp8-skipped (sort fp8-skipped #'<))))

(defun nl-llm-convert-prepare-gate-up-fusion-plan
    (tensor-map model-tensors fuse-gate-up fp8-as-q8)
  "Return b13726 `prepare_gate_up_fusion' layer decisions.

MODEL-TENSORS is a list of plists with :name and :dtype.  TENSOR-MAP is an
`nl-llm-convert-tensor-map' used after merging expert indices in source names.
Return the sorted layer IDs that must not be fused because their FP8 weights
are preserved."
  (let ((unfusable nil)
        (expert-types '("FFN_GATE_EXP" "FFN_UP_EXP" "FFN_GATE_UP_EXP")))
    (when (and fuse-gate-up (not fp8-as-q8))
      (dolist (item model-tensors)
        (let* ((name (plist-get item :name))
               (merged-name
                (replace-regexp-in-string
                 "\\(\\.experts\\)\\.[0-9]+\\." "\\1." name))
               (mapped (nl-llm-convert-tensor-type-and-name
                        tensor-map merged-name '(".weight")))
               (tensor-type (car-safe mapped))
               (new-name (cdr-safe mapped)))
          (when (and (member tensor-type expert-types)
                     (string-suffix-p ".weight" new-name)
                     (equal (plist-get item :dtype) "float8_e4m3fn"))
            (let ((bid (cl-loop for part in (split-string new-name "\\." t)
                                when (string-match-p "\\`[0-9]+\\'" part)
                                return (string-to-number part))))
              (if bid
                  (cl-pushnew bid unfusable :test #'eql)
                (error "StopIteration")))))))
    (sort unfusable #'<)))

(defun nl-llm-convert-hadamard-folded-names (manifest cached cached-present)
  "Return the source names from a Hadamard MANIFEST, honoring CACHE.

MANIFEST is the parsed JSON object or nil when the file is absent.  CACHE is
returned unchanged when CACHED-PRESENT is non-nil, including an empty list,
matching the cached set behavior of b13726 `hadamard_folded_names'."
  (if cached-present
      cached
    (let (names)
      (when manifest
        (dolist (record (gethash "tensors" manifest))
          (when (and (hash-table-p record)
                     (stringp (gethash "name" record)))
            (cl-pushnew (gethash "name" record) names :test #'equal))))
      (sort names #'string<))))

(defun nl-llm-convert--hadamard-repr (value)
  "Format a manifest VALUE as Python repr for Hadamard validation errors."
  (cond ((stringp value) (nl-llm-convert--python-repr value))
        ((eq value t) "True")
        ((eq value :false) "False")
        ((or (null value) (eq value :null)) "None")
        ((numberp value) (format "%s" value))
        (t (nl-llm-convert--python-repr (nl-llm-convert--python-str value)))))

(defun nl-llm-convert-filter-base-tensor-name (name)
  "Return b13726 `ModelBase.filter_tensors' name normalization for NAME."
  (let ((result name))
    (when (string-suffix-p "e_score_correction_bias" result)
      (setq result
            (replace-regexp-in-string "e_score_correction_bias"
                                      "e_score_correction.bias" result t t)))
    (when (string-match-p "language_model\\." result)
      (setq result
            (replace-regexp-in-string "language_model\\." "" result t t)))
    result))

(defun nl-llm-convert-hadamard-metadata-operations
    (manifest architecture tensor-map qkv-layers hparams model-tensor-names
               &optional gdn-v-grouped manifest-path)
  "Plan b13726 `ModelBase.add_hadamard_metadata' writer operations.

MANIFEST is a parsed manifest hash table, or nil if the file is absent.
ARCHITECTURE and TENSOR-MAP select the GGUF mapping. QKV-LAYERS is the list
of layers whose Q/K/V weights are fused. HPARAMS and MODEL-TENSOR-NAMES are
the source hparams and indexed HF names used for tied-output validation.
Return ordered writer operations, or nil when there is no manifest."
  (when manifest
    (let* ((schema (gethash "schema_version" manifest))
           (transform (gethash "transform" manifest))
           (block-size (and (hash-table-p transform)
                            (gethash "block_size" transform)))
           (block-size-integer (cond ((eq block-size t) 1)
                                     ((eq block-size :false) 0)
                                     (t block-size)))
           (sign-mode (and (hash-table-p transform)
                           (gethash "sign_mode" transform)))
           (sign-widths nil) (sign-values nil)
           (records (gethash "tensors" manifest))
           (weight-names nil) (inverse-names nil)
           (operations nil))
      (unless (or (memq schema '(1 2 3))
                  ;; Python bool is an int; preserve its equality semantics.
                  (eq schema t))
        (error "ValueError: Unsupported Hadamard manifest: %s"
               (or manifest-path "hadamard_packing.json")))
      (when (eq schema t) (setq schema 1))
      (unless (equal (gethash "kind" manifest) "hadamard-weight-fold")
        (error "ValueError: Unsupported Hadamard manifest: %s"
               (or manifest-path "hadamard_packing.json")))
      (unless (equal (gethash "status" manifest) "requires-matching-runtime")
        (error "ValueError: Unexpected Hadamard manifest status: %s"
               (nl-llm-convert--hadamard-repr (gethash "status" manifest))))
      (unless (hash-table-p transform)
        (error "ValueError: Hadamard manifest is missing transform metadata"))
      (unless (and (integerp block-size-integer) (> block-size-integer 0)
                   (= (logand block-size-integer (1- block-size-integer)) 0))
        (error "ValueError: Invalid Hadamard block size: %s"
               (nl-llm-convert--hadamard-repr block-size)))
      (unless (equal (gethash "name" transform)
                     "normalized-signed-sylvester-walsh-hadamard")
        (error "ValueError: Unsupported Hadamard transform: %s"
               (nl-llm-convert--hadamard-repr (gethash "name" transform))))
      (unless (member sign-mode '("identity" "explicit"))
        (error "ValueError: Unsupported Hadamard sign mode: %s"
               (nl-llm-convert--hadamard-repr sign-mode)))
      (when (equal sign-mode "explicit")
        (let ((signs (gethash "signs" manifest)))
          (unless (and (hash-table-p signs) (> (hash-table-count signs) 0))
            (error "ValueError: explicit sign mode requires a signs table"))
          (let (entries)
            (maphash (lambda (key value)
                       (push (cons (string-to-number key) (cons key value)) entries))
                     signs)
            (dolist (entry (sort entries (lambda (a b) (< (car a) (car b)))))
              (let* ((width (car entry)) (vec (cddr entry)))
                (unless (and (> width 0) (= (% width block-size-integer) 0))
                  (error "ValueError: sign width %d must be positive and a multiple of block size %d"
                         width block-size))
                (unless (and (listp vec) (= (length vec) width)
                             (cl-every (lambda (v) (member v '(-1 1 t))) vec))
                  (error "ValueError: invalid sign vector for width %d" width))
                (push width sign-widths)
                (dolist (v vec) (push (if (eq v t) 1 v) sign-values)))))))
      (setq sign-widths (nreverse sign-widths)
            sign-values (nreverse sign-values))
      (unless (and (listp records) records)
        (error "ValueError: Hadamard manifest has no folded tensors"))
      (unless (member architecture '("LLAMA" "QWEN3" "QWEN3MOE"
                                     "QWEN35" "QWEN35MOE" "QWEN3NEXT" "LFM3"))
        (error "ValueError: Hadamard folding is not verified for arch %s; the runtime would load the GGUF without applying the activation transform"
               architecture))
      (dolist (record records)
        (unless (and (hash-table-p record) (stringp (gethash "name" record)))
          (error "ValueError: Hadamard manifest has an invalid tensor record"))
        (let* ((source (gethash "name" record))
               (axis (gethash "axis" record))
               (role (gethash "role" record "fold-before-matmul"))
               (filtered (nl-llm-convert-filter-base-tensor-name source))
               (mapped (nl-llm-convert-map-tensor-name tensor-map filtered)))
          (unless (eql axis -1)
            (error "ValueError: Unsupported Hadamard tensor axis for %s"
                   (nl-llm-convert--python-repr source)))
          (unless (member role '("fold-before-matmul" "inverse-after-lookup"))
            (error "ValueError: Unsupported Hadamard tensor role for %s: %s"
                   (nl-llm-convert--python-repr source)
                   (nl-llm-convert--hadamard-repr role)))
          (if (equal role "inverse-after-lookup")
              (if (equal mapped "token_embd.weight")
                  (push mapped inverse-names)
                (error "ValueError: Hadamard tensor %s maps to %s, which is not a verified inverse-after-lookup table"
                       (nl-llm-convert--python-repr source)
                       (nl-llm-convert--python-repr mapped)))
            (unless (string-match-p
                     "\\`\\(?:output\\.weight\\|blk\\.[0-9]+\\.\\(?:attn_q\\|attn_k\\|attn_v\\|attn_qkv\\|attn_gate\\|attn_output\\|ffn_gate\\|ffn_up\\|ffn_down\\|ffn_gate_exps\\|ffn_up_exps\\|ffn_down_exps\\|ffn_gate_up_exps\\|ffn_gate_shexp\\|ffn_up_shexp\\|ffn_down_shexp\\|ssm_out\\|shortconv\\.in_proj\\|shortconv\\.out_proj\\)\\.weight\\)\\'"
                     mapped)
              (error "ValueError: Hadamard tensor %s maps to %s, which is not on a verified Hadamard-aware matmul path"
                     (nl-llm-convert--python-repr source)
                     (nl-llm-convert--python-repr mapped)))
            (push mapped weight-names))))
      (setq weight-names (nreverse weight-names)
            inverse-names (nreverse inverse-names))
      (dolist (bid (sort (copy-sequence qkv-layers) #'<))
        (let* ((qkv (mapcar (lambda (key)
                              (nl-llm-convert-format-model-tensor-name
                               architecture key bid))
                            '("ATTN_Q" "ATTN_K" "ATTN_V")))
               (count (cl-count-if (lambda (name) (member name weight-names)) qkv)))
          (unless (or (= count 0) (= count 3))
            (error "ValueError: --fuse-qkv needs all of Q, K and V folded in layer %d, or none of them"
                   bid))
          (when (= count 3)
            (setq weight-names
                  (append (cl-remove-if (lambda (name) (member name qkv)) weight-names)
                          (list (nl-llm-convert-format-model-tensor-name
                                 architecture "ATTN_QKV" bid)))))))
      (let ((tied-output (gethash "tied_output" manifest :absent)))
        (unless (or (eq tied-output :absent) (eq tied-output t) (eq tied-output :false))
          (error "ValueError: Hadamard schema 3 requires tied_output=true; older schemas forbid it"))
        (setq tied-output (eq tied-output t))
        (unless (eq (= schema 3) tied-output)
          (error "ValueError: Hadamard schema 3 requires tied_output=true; older schemas forbid it"))
        (when tied-output
          (unless (equal inverse-names '("token_embd.weight"))
            (error "ValueError: Tied Hadamard output requires one latent token embedding"))
          (unless (nl-llm-convert--python-truthy-p (gethash "tie_word_embeddings" hparams))
            (error "ValueError: Tied Hadamard output requires tie_word_embeddings=true"))
          (when (or (member "output.weight" weight-names)
                    (cl-some (lambda (name)
                               (equal (nl-llm-convert-tensor-name
                                       tensor-map name '(".weight" ".bias"))
                                      "output.weight"))
                             model-tensor-names))
            (error "ValueError: Tied Hadamard output must not carry a separate output head"))
          (push '(add_prism_hadamard_tied_output t) operations))
        (when (and (not tied-output) (member "token_embd.weight" inverse-names)
                   (nl-llm-convert--python-truthy-p (gethash "tie_word_embeddings" hparams)))
          (error "ValueError: A tied latent embedding requires Hadamard schema 3 and tied_output=true"))
        (push (list 'add_prism_hadamard_version (if tied-output 2 1)) operations)
        (push (list 'add_prism_hadamard_block_size block-size) operations)
        (push '(add_prism_hadamard_transform "normalized-sylvester-walsh-hadamard") operations)
        (push '(add_prism_hadamard_axis "input-last-dimension") operations)
        (push (list 'add_prism_hadamard_sign_mode sign-mode) operations)
        (push (list 'add_prism_hadamard_weight_names weight-names) operations)
        (when (equal sign-mode "explicit")
          (push (list 'add_prism_hadamard_sign_widths sign-widths) operations)
          (push (list 'add_prism_hadamard_sign_values sign-values) operations))
        (when inverse-names
          (push (list 'add_prism_hadamard_inverse_weight_names inverse-names) operations))
        (when gdn-v-grouped
          (push '(add_prism_hadamard_gdn_v_grouped t) operations))
        (nreverse operations)))))

(defun nl-llm-convert--json-object-file (file)
  "Read JSON FILE to a hash table with arrays as lists."
  (with-temp-buffer
    (insert-file-contents file)
    (json-parse-buffer :object-type 'hash-table :array-type 'list)))

(cl-defun nl-llm-convert-load-hparams
    (directory &optional mistral-format (guess t))
  "Load and normalize model hparams from DIRECTORY.

MISTRAL-FORMAT selects `params.json'.  GUESS enables registered custom
loaders before the standard local `config.json' JSON fallback.  This mirrors
the fallback path of b13726 `ModelBase.load_hparams'."
  (if mistral-format
      (nl-llm-convert--json-object-file
       (expand-file-name "params.json" directory))
    (let* ((guessed (and guess
                         (file-directory-p directory)
                         (nl-llm-convert-load-hparams-guess directory)))
           (config (or guessed
                       (nl-llm-convert--json-object-file
                        (expand-file-name "config.json" directory)))))
      (dolist (mapping '(("llm_config" . "text_config")
                         ("lm_config" . "text_config")
                         ("thinker_config" . "text_config")
                         ("language_config" . "text_config")
                         ("lfm" . "text_config")))
        (let* ((missing (make-symbol "missing"))
               (value (gethash (car mapping) config missing)))
          (unless (eq value missing)
            (puthash (cdr mapping)
                     (if (equal (car mapping) "thinker_config")
                         (gethash "text_config" value)
                       value)
                     config))))
      config)))

(defun nl-llm-convert-index-local-safetensors
    (directory prefix &optional mistral-format tensor-filter)
  "Index local safetensors under DIRECTORY using PREFIX.

Read only safetensors headers and return deferred tensor descriptors.  When
MISTRAL-FORMAT is non-nil, do not consult Hugging Face index files.  TENSOR-
FILTER receives each source name and returns a target name, or nil to skip it.
This ports the safetensors branch of b13726 `index_local_tensors'."
    (let* ((parts (nl-llm-convert-model-part-names directory prefix
                                                  ".safetensors"))
         (index-path (expand-file-name
                      (concat prefix ".safetensors.index.json") directory))
         (safetensors-p (or parts
                            (and (not mistral-format)
                                 (file-exists-p index-path))))
         (tensor-index (make-hash-table :test 'equal))
         (tensor-parts (make-hash-table :test 'equal))
         (source-names (make-hash-table :test 'equal))
         (tensors (make-hash-table :test 'equal)) (order nil)
         (weight-map (make-hash-table :test 'equal)))
    (unless safetensors-p
      (let ((bin-parts (nl-llm-convert-model-part-names
                        directory "pytorch_model" ".bin")))
        (when bin-parts
          (error "PyTorch checkpoint indexing is not ported yet: %s"
                 (car bin-parts)))))
    (when (and (not mistral-format) safetensors-p
               (file-exists-p index-path))
      (let* ((index (with-temp-buffer
                      (insert-file-contents index-path)
                      (json-parse-buffer :object-type 'hash-table
                                         :array-type 'list)))
             (index-map (gethash "weight_map" index)))
        (unless (hash-table-p index-map)
          (error "%s" (concat "Can" (string 39) "t load " (string 39)
                               "weight_map" (string 39) " from " (string 39)
                               (file-name-nondirectory index-path) (string 39))))
        (setq weight-map index-map)
        (maphash (lambda (name _part) (puthash name t tensor-index)) index-map)
        (let (mapped-parts)
          (maphash (lambda (_name part)
                     (unless (stringp part)
                       (error "weight_map shard name must be a string"))
                     (cl-pushnew part mapped-parts :test #'equal))
                   index-map)
          (setq parts (sort mapped-parts #'string<)))))
    (dolist (part parts)
      (let* ((path (expand-file-name part directory))
             (opened (nl-llm-gguf-safetensors-open path)))
        (dolist (name (sort (nl-llm-gguf-safetensors-keys opened) #'string<))
          (when (gethash name tensor-parts)
            (error "%s" (concat "Duplicate tensor " (string 39) (string 39)
                                 name (string 39) (string 39) " found in "
                                 (string 39) (string 39) part (string 39)
                                 (string 39))))
          (puthash name part tensor-parts)
          (let ((target (if tensor-filter (funcall tensor-filter name) name)))
            (puthash name target source-names)
            (when target
              (unless (gethash target tensors)
                (push target order))
              (puthash target (list :file opened :source-name name
                                    :descriptor (nl-llm-gguf-safetensors-tensor
                                                 opened name))
                       tensors))))))
    (when (> (hash-table-count tensor-index) 0)
      (let (missing extra missing-parts)
        (maphash (lambda (name _value)
                   (unless (gethash name tensor-parts) (push name missing)))
                 tensor-index)
        (maphash (lambda (name _value)
                   (unless (gethash name tensor-index) (push name extra)))
                 tensor-parts)
        (setq missing (sort missing #'string<)
              extra (sort extra #'string<))
        (when (or missing extra)
          (dolist (name missing)
            (let ((part (gethash name weight-map)))
              (when part (cl-pushnew part missing-parts :test #'equal))))
          (setq missing-parts (sort missing-parts #'string<))
          (if (and (null extra) missing-parts)
              (error "Missing or incomplete model files: %s\nMissing tensors: %s"
                     (nl-llm-convert--python-string-list missing-parts)
                     (nl-llm-convert--python-string-list missing))
            (error "Mismatch between weight map and model parts for tensor names:\nMissing tensors: %s\nExtra tensors: %s"
                   (nl-llm-convert--python-string-list missing)
                   (nl-llm-convert--python-string-list extra))))))
    (nl-llm-convert-index--make :tensors tensors
                                :source-names source-names
                                :backend 'safetensors
                                :order (nreverse order))))

(defun nl-llm-convert-index-map-tensors (index callback)
  "Call CALLBACK for each tensor in INDEX, in b13726 source insertion order.
The callback receives target name, descriptor, and raw bytes for only one
tensor at a time.  Return INDEX when all tensors have been consumed."
  (dolist (name (nl-llm-convert-index-order index))
    (let* ((entry (gethash name (nl-llm-convert-index-tensors index)))
           (descriptor (plist-get entry :descriptor))
           (file (plist-get entry :file))
           (source-name (plist-get entry :source-name))
           (bytes (nl-llm-gguf-safetensors-string file source-name)))
      (funcall callback name descriptor bytes)))
  index)

(defun nl-llm-convert-get-model-architecture (hparams model-type)
  "Return the b13726 model architecture in HPARAMS for MODEL-TYPE.

HPARAMS is a hash table decoded from config.json.  MODEL-TYPE is the symbol
`text' or `mmproj'.  This follows `get_model_architecture' in
`src/conversion/base.py'."
  (let* ((text-config (gethash "text_config" hparams
                               (make-hash-table :test 'equal)))
         (vision-config (gethash "vision_config" hparams
                                 (make-hash-table :test 'equal)))
         (architectures (gethash "architectures" hparams))
         (ssm-config (gethash "ssm_cfg" hparams))
         (arch (cond ((and (listp architectures) architectures)
                      (car architectures))
                     ((and (vectorp architectures) (> (length architectures) 0))
                      (aref architectures 0))
                     ((hash-table-p ssm-config)
                      (concat (gethash "layer" ssm-config "Mamba")
                              "ForCausalLM"))))
         (special-text-architectures
          '("NEOChatModel" "StepVLForConditionalGeneration"
            "Sarashina2VisionForCausalLM"
            "Exaone4_5_ForConditionalGeneration"
            "Step3p7ForConditionalGeneration" "KimiK3ForConditionalGeneration"
            "KimiK31ForConditionalGeneration"
            "Nemotron3_5TranscribeForConditionalGeneration"
            "HiggsAudio3Model")))
    (if (and (eq model-type 'text)
             (member arch special-text-architectures))
        arch
      (let ((selected
             (cond ((eq model-type 'text)
                    (nl-llm-convert--nested-architecture text-config))
                   ((eq model-type 'mmproj)
                    (nl-llm-convert--nested-architecture vision-config)))))
        (when selected (setq arch (cdr selected)))
        (when (or (null arch) (eq arch :null))
          (let ((selected (nl-llm-convert--nested-architecture text-config)))
            (when selected (setq arch (cdr selected)))))
        (if (or (null arch) (eq arch :null))
            (let ((model-type-value (gethash "model_type" hparams)))
              (if (or (null model-type-value) (eq model-type-value :null))
                  (error "Failed to detect model architecture")
                model-type-value))
          arch)))))

(provide 'nl-llm-convert-base)

;;; nl-llm-convert-base.el ends here
