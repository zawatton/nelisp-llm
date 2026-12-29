;;; nl-llm-convert-vocab.el --- HF vocabulary conversion helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)
(require 'json)
(require 'subr-x)
(require 'nl-llm-convert-pretokenizer-data)
(require 'nl-llm-vocab)

(cl-defstruct (nl-llm-convert-special-vocab
               (:constructor nl-llm-convert-special-vocab-create (&optional n-vocab)))
  "Mutable special-token subset used while loading tokenizer metadata."
  n-vocab special-token-ids normalizer-nfc normalizer-lowercase
  normalizer-strip-accents metaspace-prepend-scheme special-token-types
  merges load-merges add-special-token clean-spaces chat-template)

(defun nl-llm-convert-special-vocab-set-token (vocab type token-id)
  "Apply b13726 `SpecialVocab._set_special_token' to TOKEN-ID.
TYPE is the token category string.  Return VOCAB."
  (let* ((integer-id (cond ((integerp token-id) token-id)
                           ((eq token-id t) 1)
                           ((eq token-id :false) 0)))
         (limit (nl-llm-convert-special-vocab-n-vocab vocab))
         (ids (or (nl-llm-convert-special-vocab-special-token-ids vocab)
                  (let ((table (make-hash-table :test 'equal)))
                    (setf (nl-llm-convert-special-vocab-special-token-ids vocab) table)
                    table))))
    (when integer-id
      (when (< integer-id 0)
        (error "invalid value for special token type %s: %s" type integer-id))
      (when (or (null limit) (eq limit :null) (< integer-id limit))
        (unless (gethash type ids)
          (puthash type token-id ids))))
    vocab))

(defun nl-llm-convert-special-vocab-load-config (vocab config)
  "Apply b13726 `SpecialVocab._try_load_from_config_json' to CONFIG.
CONFIG is the decoded config object, or `:missing' when config.json is absent.
Return whether the file existed."
  (if (eq config :missing)
      :false
    (let ((types (or (nl-llm-convert-special-vocab-special-token-types vocab)
                     '("bos" "eos" "unk" "sep" "pad" "cls" "mask"))))
      (dolist (type types)
        (let ((token-id (gethash (concat type "_token_id") config))
              (missing (make-symbol "missing")))
          (when (and (or (null token-id) (eq token-id :null))
                     (not (eq (gethash "text_config" config missing) missing)))
            (setq token-id
                  (gethash (concat type "_token_id")
                           (gethash "text_config" config))))
          (nl-llm-convert-special-vocab-set-token vocab type token-id)))
      t)))

(defun nl-llm-convert-special-vocab-load-merges-file (vocab path)
  "Apply b13726 `SpecialVocab._try_load_merges_txt' to PATH.
PATH names a merges.txt file.  Return true when it exists, and update VOCAB."
  (if (not (file-exists-p path))
      :false
    (let* ((lines (with-temp-buffer
                    (insert-file-contents path)
                    (split-string (buffer-string) "\n")))
           (first (if lines (string-trim (car lines)) ""))
           (has-header (string-prefix-p "#" first))
           (line-number (if has-header 1 0))
           (remaining (if has-header (cdr lines) lines))
           (merges nil))
      (dolist (raw-line remaining)
        (setq line-number (1+ line-number))
        (let* ((line (string-trim raw-line))
               (parts (if (string-empty-p line) nil
                        (split-string line "[[:space:]]+" t))))
          (when parts
            (if (= (length parts) 2)
                (push (concat (car parts) " " (cadr parts)) merges)
              ;; b13726 logs malformed entries and continues.
              (ignore line-number)))))
      (setf (nl-llm-convert-special-vocab-merges vocab) (nreverse merges))
      t)))

(defun nl-llm-convert-special-vocab-load-tokenizer-merges (vocab model)
  "Apply b13726 tokenizer JSON merge handling to MODEL.
The merge path is active only when VOCAB's `load-merges' field is non-nil."
  (when (and (nl-llm-convert-special-vocab-load-merges vocab)
             (not (eq (nl-llm-convert-special-vocab-load-merges vocab) :false)))
    (let ((merges (gethash "merges" model)))
      (when (and (listp merges) merges)
        (let ((first (car merges)))
          (cond
           ((stringp first)
            (setf (nl-llm-convert-special-vocab-merges vocab) merges))
           ((listp first)
            (unless
                (cl-every (lambda (pair)
                            (and (listp pair) (= (length pair) 2)
                                 (stringp (car pair)) (stringp (cadr pair))))
                          merges)
              (error "Unknown tokenizer merges format"))
            (setf (nl-llm-convert-special-vocab-merges vocab)
                  (mapcar (lambda (pair)
                            (mapconcat (lambda (part)
                                         (replace-regexp-in-string
                                          " " (string #x120) part t t))
                                       pair " "))
                          merges)))
           (t (error "Unknown tokenizer merges format")))))))
  vocab)

(defun nl-llm-convert-json-truthy-p (value)
  "Return Python-style truth of JSON VALUE for b13726 compatibility."
  (not (or (null value) (eq value :null) (eq value :false)
           (and (stringp value) (string-empty-p value))
           (and (hash-table-p value) (= (hash-table-count value) 0)))))

(defun nl-llm-convert-special-vocab-apply-tokenizer-config
    (vocab config added-tokens &optional tokenizer-present)
  "Apply b13726 tokenizer-config metadata to VOCAB.
CONFIG is decoded tokenizer_config.json and ADDED-TOKENS is the tokenizer.json list.
TOKENIZER-PRESENT enables b13726 BOS/EOS fallback from CLS/SEP values."
  (let ((chat-template (gethash "chat_template" config :missing))
        (clean-spaces (gethash "clean_up_tokenization_spaces" config))
        (types (or (nl-llm-convert-special-vocab-special-token-types vocab)
                   '("bos" "eos" "unk" "sep" "pad" "cls" "mask"))))
    (when (and tokenizer-present (not (eq tokenizer-present :false)))
      (let ((bos (gethash "bos_token" config))
            (cls (gethash "cls_token" config))
            (eos (gethash "eos_token" config))
            (sep (gethash "sep_token" config)))
        (when (and (not (nl-llm-convert-json-truthy-p bos))
                   (nl-llm-convert-json-truthy-p cls))
          (puthash "bos_token" cls config))
        (when (and (not (nl-llm-convert-json-truthy-p eos))
                   (nl-llm-convert-json-truthy-p sep))
          (puthash "eos_token" sep config))))
    (when (or (eq chat-template :null) (stringp chat-template) (listp chat-template))
      (unless (eq chat-template :missing)
        (setf (nl-llm-convert-special-vocab-chat-template vocab) chat-template)))
    (when (or (eq clean-spaces t) (eq clean-spaces :false))
      (setf (nl-llm-convert-special-vocab-clean-spaces vocab) clean-spaces))
    (dolist (type types)
      (let* ((add-key (concat "add_" type "_token"))
             (add-entry (gethash add-key config))
             (add-map (or (nl-llm-convert-special-vocab-add-special-token vocab)
                          (let ((table (make-hash-table :test 'equal)))
                            (setf (nl-llm-convert-special-vocab-add-special-token vocab) table)
                            table))))
        (when (or (eq add-entry t) (eq add-entry :false))
          (when (eq (gethash type add-map 'missing) 'missing)
            (puthash type add-entry add-map)))
        (let* ((entry (gethash (concat type "_token") config))
               (content (cond ((stringp entry) entry)
                              ((hash-table-p entry)
                               (let ((value (gethash "content" entry)))
                                 (and (stringp value) value)))))
               (token-id nil)
               (found nil)
               (remaining added-tokens))
          (when content
            (while (and remaining (not found))
              (let ((added (car remaining)))
                (setq remaining (cdr remaining))
                (when (and (hash-table-p added)
                           (equal (gethash "content" added) content))
                  (setq token-id (gethash "id" added) found t))))
            (when found
              (nl-llm-convert-special-vocab-set-token vocab type token-id)))))))
  vocab)

(defun nl-llm-convert-special-vocab-load-chat-template (vocab config directory)
  "Apply b13726 chat-template file precedence under DIRECTORY.
CONFIG is the decoded tokenizer_config.json object.  Return VOCAB."
  (when (and (hash-table-p config) (> (hash-table-count config) 0))
    (let* ((template (gethash "chat_template" config :null))
           (jinja-file (expand-file-name "chat_template.jinja" directory))
           (json-file (expand-file-name "chat_template.json" directory)))
      (cond
       ((file-exists-p jinja-file)
        (let ((main (with-temp-buffer
                      (insert-file-contents jinja-file)
                      (buffer-string)))
              (additional-dir (expand-file-name "additional_chat_templates" directory)))
          (let ((additional (if (file-directory-p additional-dir)
                                (nreverse (directory-files additional-dir t "\\.jinja\\'" t))
                              nil)))
            (setq template
                  (if additional
                      (cons (let ((entry (make-hash-table :test 'equal)))
                              (puthash "name" "default" entry)
                              (puthash "template" main entry)
                              entry)
                            (mapcar (lambda (file)
                                      (let ((entry (make-hash-table :test 'equal)))
                                        (puthash "name" (file-name-sans-extension
                                                         (file-name-nondirectory file)) entry)
                                        (puthash "template"
                                                 (with-temp-buffer
                                                   (insert-file-contents file)
                                                   (buffer-string)) entry)
                                        entry))
                                    additional))
                    main)))))
       ((file-exists-p json-file)
        (setq template
              (with-temp-buffer
                (insert-file-contents json-file)
                (gethash "chat_template"
                         (json-parse-buffer :object-type 'hash-table
                                            :array-type 'list :false-object :false
                                            :null-object :null) :null)))))
      (when (or (eq template :null) (stringp template) (listp template))
        (setf (nl-llm-convert-special-vocab-chat-template vocab) template))))
  vocab)

(defun nl-llm-convert-special-vocab-template-entry-id (entry kind)
  "Return b13726's nested special entry ID for KIND in ENTRY."
  (let ((nested (and (hash-table-p entry) (gethash kind entry))))
    (and (hash-table-p nested) (gethash "id" nested))))

(defun nl-llm-convert-special-vocab-template-sequence-id (entry)
  "Return a TemplateProcessing sequence ID from ENTRY, or nil."
  (let ((nested (and (hash-table-p entry) (gethash "Sequence" entry))))
    (and (hash-table-p nested) (gethash "id" nested))))

(defun nl-llm-convert-token-look-special-p (token)
  "Apply b13726 `ModelBase.does_token_look_special' to UTF-8 TOKEN bytes.
TOKEN may be a multibyte string or an unibyte UTF-8 string."
  (let ((text (if (multibyte-string-p token)
                  token
                (decode-coding-string token 'utf-8))))
    (or (member text '("<pad>" "<mask>" "<2mass>" "[@BOS@]"))
        (and (string-prefix-p "<|" text) (string-suffix-p "|>" text))
        (and (string-prefix-p "<｜" text) (string-suffix-p "｜>" text))
        (and (string-prefix-p "<unused" text) (string-suffix-p ">" text)))))

(defun nl-llm-convert-pretokenizer-from-hash (hash)
  "Look up b13726 `TextModel.get_vocab_base_pre' HASH in generated data."
  (gethash hash nl-llm-convert-pretokenizer-hash-map :null))

(defun nl-llm-convert-vocab-base-pre-hash (vocab)
  "Return b13726 `TextModel.get_vocab_base_pre' check-text hash for VOCAB."
  (let* ((ids (nl-llm-vocab-encode vocab nl-llm-convert-pretokenizer-check-text nil t))
         (id-list (append ids nil))
         (encoded (format "[%s]" (mapconcat #'number-to-string id-list ", "))))
    (secure-hash 'sha256 encoded)))

(defun nl-llm-convert-vocab-base-pre (vocab)
  "Apply b13726 `TextModel.get_vocab_base_pre' using VOCAB's local BPE encoder."
  (let* ((hash (nl-llm-convert-vocab-base-pre-hash vocab))
         (result (nl-llm-convert-pretokenizer-from-hash hash)))
    (if (eq result :null)
        (error "BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")
      result)))

(defun nl-llm-convert-vocab-build-base
    (vocab vocab-size added-vocab added-decoder pre encode-decode)
  "Build b13726 `TextModel.get_vocab_base' token and type arrays.
VOCAB is an ordered alist of (TOKEN . ID) entries.  VOCAB-SIZE is the
configured size, or nil to use the number of entries.  ADDED-VOCAB is a
string-keyed hash table; ADDED-DECODER maps IDs to hash tables with
`normalized' and `special' fields.  PRE is the pre-tokenizer name.  Call ENCODE-DECODE for each added token not marked normalized.
Return a plist with :tokens, :types, and :pre, matching b13726's base loop."
  (let* ((reverse (make-hash-table :test 'eql))
         (size (or vocab-size (length vocab)))
         (added (or added-vocab (make-hash-table :test 'equal)))
         (decoder (or added-decoder (make-hash-table :test 'eql)))
         (max-id nil)
         (tokens nil)
         (types nil))
    (dolist (entry vocab)
      (unless (and (consp entry) (stringp (car entry)) (integerp (cdr entry)))
        (error "invalid tokenizer vocabulary entry: %S" entry))
      (puthash (cdr entry) (car entry) reverse)
      (setq max-id (if max-id (max max-id (cdr entry)) (cdr entry))))
    (unless max-id (error "max() arg is an empty sequence"))
    (unless (< max-id size) (error "token ID %d exceeds vocabulary size %d" max-id size))
    (dotimes (id size)
      (let ((token (gethash id reverse :missing)))
        (if (eq token :missing)
            (progn
              (push (format "[PAD%d]" id) tokens)
              (push 5 types))
            (let ((added-token (gethash token added :missing))
                  (meta (gethash id decoder)))
            (if (eq added-token :missing)
                (push 1 types)
              (unless meta
                (error "missing added-token decoder entry for ID %d" id))
              (unless (memq (gethash "normalized" meta) '(t :true))
                (unless encode-decode
                  (error "added token at ID %d requires tokenizer encode/decode" id))
                (setq token (funcall encode-decode token)))
              (if (or (and meta (memq (gethash "special" meta) '(t :true)))
                      (nl-llm-convert-token-look-special-p token))
                  (push 3 types)
                (setq token (replace-regexp-in-string "▁" " " token t t))
                (push 4 types)))
            (push token tokens)))))
    (list :tokens (nreverse tokens) :types (nreverse types) :pre pre)))

(defun nl-llm-convert-vocab-load-bpe-json (file &optional vocab-size encode-decode)
  "Load BPE vocabulary data from tokenizer.json FILE.
VOCAB-SIZE overrides the size inferred from the JSON, as model hparams do.
ENCODE-DECODE handles non-normalized added tokens.  Return a plist containing
the b13726 base token/type arrays, the merges, and an encoder vocabulary."
  (let* ((root (with-temp-buffer
                 (insert-file-contents file)
                 (json-parse-buffer :object-type 'hash-table :array-type 'list
                                    :false-object :false :null-object nil)))
         (model (gethash "model" root))
         (kind (and model (gethash "type" model)))
         (model-vocab (and model (gethash "vocab" model)))
         (raw-merges (and model (gethash "merges" model)))
         (added-tokens (gethash "added_tokens" root))
         (entries nil)
         (added (make-hash-table :test 'equal))
         (decoder (make-hash-table :test 'eql))
         (merges nil))
    (unless (equal kind "BPE")
      (error "tokenizer.json model type is not BPE: %S" kind))
    (unless (hash-table-p model-vocab)
      (error "tokenizer.json BPE model has no vocabulary"))
    (maphash (lambda (text id) (push (cons text id) entries)) model-vocab)
    (setq entries (nreverse entries))
    (dolist (merge raw-merges)
      (push (cond ((stringp merge) merge)
                  ((and (listp merge) (= (length merge) 2))
                   (concat (car merge) " " (cadr merge)))
                  (t (error "invalid BPE merge in tokenizer.json: %S" merge)))
            merges))
    (setq merges (nreverse merges))
    (dolist (token added-tokens)
      (let* ((id (gethash "id" token))
             (text (gethash "content" token))
             (special (gethash "special" token))
             (normalized (gethash "normalized" token))
             (entry (assoc text entries))
             (meta (make-hash-table :test 'equal)))
        (unless (and (integerp id) (stringp text))
          (error "invalid added token in tokenizer.json: %S" token))
        (if entry (setcdr entry id) (setq entries (append entries (list (cons text id)))))
        (puthash text id added)
        (puthash "special" special meta)
        (puthash "normalized" normalized meta)
        (puthash id meta decoder)))
    (let* ((size (or vocab-size (length entries)))
           (base (nl-llm-convert-vocab-build-base entries size added decoder "gpt2"
                                                  encode-decode))
           (tokens (vconcat (plist-get base :tokens)))
           (types (vconcat (plist-get base :types)))
           (scores (make-vector size 0.0))
           (metadata (make-hash-table :test 'equal)))
      (puthash "tokenizer.ggml.model" "gpt2" metadata)
      (puthash "tokenizer.ggml.pre" "gpt2" metadata)
      (puthash "tokenizer.ggml.tokens" tokens metadata)
      (puthash "tokenizer.ggml.token_type" types metadata)
      (puthash "tokenizer.ggml.scores" scores metadata)
      (puthash "tokenizer.ggml.merges" (vconcat merges) metadata)
      (list :tokens (plist-get base :tokens)
            :types (plist-get base :types)
            :merges merges
            :vocab (nl-llm-vocab-from-gguf-metadata
                    (lambda (key) (gethash key metadata)))))))

(defun nl-llm-convert-special-vocab-apply-template-processing (vocab processor config)
  "Apply b13726 TemplateProcessing's simple BOS/SEP/EOS inference."
  (let* ((single (or (gethash "single" processor) nil))
         (pair (or (gethash "pair" processor) nil))
         (special-first nil)
         (special-last nil)
         (special-bos (if (hash-table-p config) (gethash "bos_token" config) nil))
         (special-cls (if (hash-table-p config) (gethash "cls_token" config) nil))
         (special-eos (if (hash-table-p config) (gethash "eos_token" config) nil))
         (special-sep (if (hash-table-p config) (gethash "sep_token" config) nil))
         (add-map (or (nl-llm-convert-special-vocab-add-special-token vocab)
                      (let ((table (make-hash-table :test 'equal)))
                        (setf (nl-llm-convert-special-vocab-add-special-token vocab) table)
                        table))))
    (when (> (length single) 1)
      (let ((first-id (nl-llm-convert-special-vocab-template-entry-id (car single) "SpecialToken")))
        (when (nl-llm-convert-json-truthy-p first-id)
          (setq special-first first-id)
          (if (not (nl-llm-convert-json-truthy-p config))
              (setq special-bos special-first)
            (unless (or (equal special-first special-bos) (equal special-first special-cls))
              (unless (nl-llm-convert-json-truthy-p special-bos)
                (setq special-bos special-first)
                (puthash "bos_token" special-bos config))
              (unless (nl-llm-convert-json-truthy-p special-cls)
                (setq special-cls special-first)
                (puthash "cls_token" special-cls config))))
          (puthash "bos"
                   (if (or (equal special-first special-bos) (equal special-first special-cls)) t :false)
                   add-map)))
      (let ((last-id (nl-llm-convert-special-vocab-template-entry-id (car (last single)) "SpecialToken")))
        (when (nl-llm-convert-json-truthy-p last-id)
          (setq special-last last-id)
          (if (not (nl-llm-convert-json-truthy-p config))
              (setq special-eos special-last)
            (unless (equal special-last special-eos)
              (let ((types (nl-llm-convert-special-vocab-special-token-types vocab)))
                (cond
                 ((not (member "eot" types))
                  (setf (nl-llm-convert-special-vocab-special-token-types vocab)
                        (append types '("eot")))
                  (puthash "eot_token" special-eos config))
                 ((not (member "eom" types))
                  (setf (nl-llm-convert-special-vocab-special-token-types vocab)
                        (append types '("eom")))
                  (puthash "eom_token" special-eos config))))
              (setq special-eos special-last)
              (puthash "eos_token" special-eos config)))
          (puthash "eos" (if (equal special-last special-eos) t :false) add-map))))
    (when pair
      (let* ((pair-first (car pair))
             (pair-last (car (last pair)))
             (seq-start (if (and (nl-llm-convert-json-truthy-p special-first)
                                 (equal (nl-llm-convert-special-vocab-template-entry-id
                                         pair-first "SpecialToken") special-first)) 1 0))
             (seq-stop (if (and (nl-llm-convert-json-truthy-p special-last)
                                (equal (nl-llm-convert-special-vocab-template-entry-id
                                        pair-last "SpecialToken") special-last)) -1 nil))
             (trimmed (nthcdr seq-start pair)))
        (when seq-stop (setq trimmed (butlast trimmed 1)))
        (when trimmed
          (let* ((entry-a (car trimmed))
                 (entry-b (car (last trimmed)))
                 (template-a (nl-llm-convert-special-vocab-template-sequence-id entry-a))
                 (template-b (nl-llm-convert-special-vocab-template-sequence-id entry-b)))
            (when (and (equal template-a "A") (equal template-b "B")
                       (setq trimmed (butlast (cdr trimmed) 1)))
              (let ((add-sep nil))
                (let ((entry (nl-llm-convert-special-vocab-template-entry-id
                              (car trimmed) "SpecialToken")))
                  (when (nl-llm-convert-json-truthy-p entry)
                    (when (and (or (equal entry special-sep) (equal entry special-eos))
                               (not (nl-llm-convert-json-truthy-p special-last)))
                      (setq add-sep t))))
                (when (= (length trimmed) 2)
                  (let ((entry (nl-llm-convert-special-vocab-template-entry-id
                                (cadr trimmed) "SpecialToken")))
                    (when (and (nl-llm-convert-json-truthy-p entry)
                               (or (equal entry special-sep) (equal entry special-eos)))
                      (setq add-sep t))))
                (puthash "sep" (if add-sep t :false) add-map)
                (when (and add-sep (not (nl-llm-convert-json-truthy-p special-sep))
                           (nl-llm-convert-json-truthy-p config))
                  (puthash "sep_token" special-eos config))))))))
  vocab))

(defun nl-llm-convert-special-vocab-apply-basic-post-processor (vocab post-processor config)
  "Apply b13726 ByteLevel and RobertaProcessing rules.
POST-PROCESSOR is a decoded tokenizer JSON value; CONFIG is its tokenizer config
object or `:null'.  Return VOCAB and update CONFIG when it is a hash table."
  (when (and (hash-table-p config) (> (hash-table-count config) 0))
    (let ((bos (gethash "bos_token" config))
          (cls (gethash "cls_token" config))
          (eos (gethash "eos_token" config))
          (sep (gethash "sep_token" config)))
      (when (and (not (nl-llm-convert-json-truthy-p bos))
                 (nl-llm-convert-json-truthy-p cls))
        (puthash "bos_token" cls config))
      (when (and (not (nl-llm-convert-json-truthy-p eos))
                 (nl-llm-convert-json-truthy-p sep))
        (puthash "eos_token" sep config))))
  (when (and (hash-table-p post-processor) (> (hash-table-count post-processor) 0))
    (let* ((processors-key (make-symbol "processors"))
           (processors-value (gethash "processors" post-processor processors-key))
           (processors (if (eq processors-value processors-key)
                           (list post-processor) processors-value))
           (special-bos (if (hash-table-p config) (gethash "bos_token" config) nil))
           (special-cls (if (hash-table-p config) (gethash "cls_token" config) nil))
           (special-eos (if (hash-table-p config) (gethash "eos_token" config) nil))
           (special-sep (if (hash-table-p config) (gethash "sep_token" config) nil))
           (add-map (or (nl-llm-convert-special-vocab-add-special-token vocab)
                        (let ((table (make-hash-table :test 'equal)))
                          (setf (nl-llm-convert-special-vocab-add-special-token vocab) table)
                          table))))
      (when (and (hash-table-p config) (> (hash-table-count config) 0))
        (when (and (not (nl-llm-convert-json-truthy-p special-bos))
                   (nl-llm-convert-json-truthy-p special-cls))
          (setq special-bos special-cls)
          (puthash "bos_token" special-bos config))
        (when (and (not (nl-llm-convert-json-truthy-p special-eos))
                   (nl-llm-convert-json-truthy-p special-sep))
          (setq special-eos special-sep)
          (puthash "eos_token" special-eos config)))
      (dolist (processor processors)
        (let ((type (gethash "type" processor)))
          (cond
           ((equal type "ByteLevel")
            (when (eq (gethash "bos" add-map 'missing) 'missing)
              (puthash "bos" :false add-map))
            (when (eq (gethash "eos" add-map 'missing) 'missing)
              (puthash "eos" :false add-map)))
           ((equal type "RobertaProcessing")
            (puthash "bos" t add-map)
            (puthash "eos" t add-map)
            (puthash "sep" t add-map)
            (when (and (not (nl-llm-convert-json-truthy-p special-cls))
                       (hash-table-p config) (> (hash-table-count config) 0))
              (let ((entry (gethash "cls" processor (list special-bos))))
                (when entry
                  (setq special-cls (car entry))
                  (puthash "cls_token" special-cls config))))
            (when (and (not (nl-llm-convert-json-truthy-p special-sep))
                       (hash-table-p config) (> (hash-table-count config) 0))
              (let ((entry (gethash "sep" processor (list special-eos))))
                (when entry
                  (setq special-sep (car entry))
                  (puthash "sep_token" special-sep config)))))
           ((equal type "TemplateProcessing")
            (nl-llm-convert-special-vocab-apply-template-processing
             vocab processor config)))))))
  vocab)

(defun nl-llm-convert-special-vocab-parse-normalizer (vocab normalizer)
  "Apply b13726 `SpecialVocab._parse_normalizer' to NORMALIZER."
  (let ((type (gethash "type" normalizer)))
    (cond
     ((equal type "Lowercase")
      (setf (nl-llm-convert-special-vocab-normalizer-lowercase vocab) t))
     ((equal type "NFC")
      (setf (nl-llm-convert-special-vocab-normalizer-nfc vocab) t))
     ((equal type "StripAccents")
      (setf (nl-llm-convert-special-vocab-normalizer-strip-accents vocab) t))
     ((equal type "BertNormalizer")
      (let ((missing (make-symbol "missing")))
        (let ((value (gethash "lowercase" normalizer missing)))
          (unless (eq value missing)
            (setf (nl-llm-convert-special-vocab-normalizer-lowercase vocab) value)))
        (let ((value (gethash "strip_accents" normalizer missing)))
          (unless (eq value missing)
            (setf (nl-llm-convert-special-vocab-normalizer-strip-accents vocab) value)))))
     ((equal type "Sequence")
      (dolist (child (gethash "normalizers" normalizer))
        (nl-llm-convert-special-vocab-parse-normalizer vocab child))))
  vocab))

(defun nl-llm-convert-special-vocab-parse-pre-tokenizer (vocab pre-tokenizer)
  "Apply b13726 `SpecialVocab._parse_pre_tokenizer' to PRE-TOKENIZER."
  (let ((type (gethash "type" pre-tokenizer)))
    (cond
     ((equal type "Metaspace")
      (let* ((missing (make-symbol "missing"))
             (scheme (gethash "prepend_scheme" pre-tokenizer missing)))
        (unless (eq scheme missing)
          (setf (nl-llm-convert-special-vocab-metaspace-prepend-scheme vocab) scheme))))
     ((equal type "Sequence")
      (dolist (child (gethash "pretokenizers" pre-tokenizer))
        (nl-llm-convert-special-vocab-parse-pre-tokenizer vocab child))))
  vocab))

(provide 'nl-llm-convert-vocab)
;;; nl-llm-convert-vocab.el ends here
