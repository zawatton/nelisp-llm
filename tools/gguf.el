;;; gguf.el --- GGUF split and merge command -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)

(defconst nl-llm-gguf-cli--split-keys
  '("split.no" "split.count" "split.tensors.count")
  "Metadata keys managed by the GGUF split operation.")

(defun nl-llm-gguf-cli--raw-fields (gguf &optional split-index split-count total-tensors)
  "Return ordered metadata fields for a split numbered SPLIT-INDEX."
  (let ((fields nil))
    (when (= split-index 0)
      (dolist (key (nl-llm-gguf-keys gguf))
        (unless (member key nl-llm-gguf-cli--split-keys)
          (push (gethash key (nl-llm-gguf-metadata-raw gguf)) fields))))
    (setq fields (nreverse fields))
    (setq fields (append fields
                         (list (nl-llm-gguf-write-u16-field "split.no" split-index)
                               (nl-llm-gguf-write-i32-field
                                "split.tensors.count" total-tensors)
                               (nl-llm-gguf-write-u16-field "split.count" split-count))))))

(defun nl-llm-gguf-cli--split-path (prefix index count)
  "Return the b13726 split path for PREFIX, INDEX, and COUNT."
  (format "%s-%05d-of-%05d.gguf" prefix (1+ index) count))

(defun nl-llm-gguf-cli--split-plan (gguf max-tensors max-bytes no-first)
  "Plan tensor groups for GGUF using MAX-TENSORS or MAX-BYTES."
  (let ((names (nl-llm-gguf-tensor-order gguf)) (groups nil)
        (current nil) (current-bytes 0))
    (when no-first (push nil groups))
    (dotimes (i (length names))
      (let* ((name (nth i names))
             (tensor (nl-llm-gguf-tensor gguf name))
             (padded (* 32 (/ (+ (plist-get tensor :bytes) 31) 32)))
             (size-split (and max-bytes (> (+ current-bytes padded) max-bytes)))
             (count-split (and (not max-bytes) (> i 0) (= (% i max-tensors) 0))))
        (when (or size-split count-split)
          (when (null current)
            (error "gguf-split: one of splits would have zero tensors"))
          (push (nreverse current) groups)
          (setq current nil current-bytes 0))
        (push name current)
        (setq current-bytes (+ current-bytes padded))))
    (push (nreverse current) groups)
    (nreverse groups)))

(defun nl-llm-gguf-cli-split (input prefix &optional max-tensors max-bytes no-first dry-run)
  "Split INPUT to PREFIX using the b13726 tensor and size rules."
  (let* ((gguf (nl-llm-gguf-open input))
         (groups (nl-llm-gguf-cli--split-plan
                  gguf (or max-tensors 128) max-bytes no-first))
         (count (length groups))
         (total (length (nl-llm-gguf-tensor-order gguf))))
    (when (> count 65535) (error "gguf-split: too many output splits"))
    (princ (format "n_split: %d\n" count))
    (dotimes (i count)
      (let* ((path (nl-llm-gguf-cli--split-path prefix i count))
             (fields (nl-llm-gguf-cli--raw-fields gguf i count total))
             (records (mapcar (lambda (name)
                                (plist-put (nl-llm-gguf-write--tensor-record gguf name)
                                           :full-dims t))
                              (nth i groups)))
             (meta-size (length (nl-llm-gguf-write--header-records
                                 (nl-llm-gguf-version gguf)
                                 (nl-llm-gguf-alignment gguf) fields records)))
             (total-size (+ meta-size (cl-loop for record in records
                                               sum (plist-get record :bytes)))))
        (princ (format "split %05d: n_tensors = %d, total_size = %dM\n"
                       (1+ i) (length records) (/ total-size 1000000)))
        (unless dry-run
          (princ (format "Writing file %s ... " path))
          (nl-llm-gguf-write-records
           path (nl-llm-gguf-version gguf) (nl-llm-gguf-alignment gguf)
           fields records)
          (princ "done\n"))))
    groups))

(defun nl-llm-gguf-cli--split-prefix (path count)
  "Return the filename prefix in first split PATH with COUNT splits."
  (let ((base (file-name-nondirectory path)))
    (unless (string-match
             (format "\\`\\(.*\\)-00001-of-%05d\\.gguf\\'" count) base)
      (error "gguf-merge: unexpected input file name: %s" path))
    (expand-file-name (match-string 1 base) (file-name-directory path))))

(defun nl-llm-gguf-cli--merge-fields (gguf)
  "Return first split's raw metadata with split.count reset to zero."
  (let ((fields nil) (found nil))
    (dolist (key (nl-llm-gguf-keys gguf))
      (if (equal key "split.count")
          (progn (setq found t)
                 (push (nl-llm-gguf-write-u16-field key 0) fields))
        (push (gethash key (nl-llm-gguf-metadata-raw gguf)) fields)))
    (unless found (error "gguf-merge: input file does not contain split.count"))
    (nreverse fields)))

(defun nl-llm-gguf-cli-merge (first output &optional dry-run delete-splits)
  "Merge FIRST split and its siblings to OUTPUT."
  (when (file-exists-p output) (error "gguf-merge: output file already exists"))
  (let* ((first-gguf (nl-llm-gguf-open first))
         (split-count (nl-llm-gguf-get first-gguf "split.count"))
         (total-expected (nl-llm-gguf-get first-gguf "split.tensors.count"))
         (prefix nil)
         (files nil) (records nil) (names (make-hash-table :test 'equal))
         (total 0))
    (unless (and (integerp split-count) (> split-count 0))
      (error "gguf-merge: invalid split count"))
    (unless (integerp total-expected) (error "gguf-merge: invalid tensor count"))
    (setq prefix (nl-llm-gguf-cli--split-prefix first split-count))
    (dotimes (i split-count)
      (let* ((path (nl-llm-gguf-cli--split-path prefix i split-count))
             (gguf (if (= i 0) first-gguf (nl-llm-gguf-open path))))
        (unless (= (nl-llm-gguf-get gguf "split.no") i)
          (error "gguf-merge: %s is not split %d of %d" path (1+ i) split-count))
        (unless (= (nl-llm-gguf-get gguf "split.count") split-count)
          (error "gguf-merge: split count mismatch in %s" path))
        (push path files)
        (dolist (name (nl-llm-gguf-tensor-order gguf))
          (when (gethash name names) (error "gguf-merge: duplicate tensor %s" name))
          (puthash name t names)
          (push (nl-llm-gguf-write--tensor-record gguf name) records)
          (setq total (1+ total)))))
    (unless (= total total-expected)
      (error "gguf-merge: splits contain %d tensors, expected %d" total total-expected))
    (unless dry-run
      (nl-llm-gguf-write-records
       output (nl-llm-gguf-version first-gguf) (nl-llm-gguf-alignment first-gguf)
       (nl-llm-gguf-cli--merge-fields first-gguf) (nreverse records))
      (when delete-splits (dolist (path files) (delete-file path))))
    total))

(defun nl-llm-gguf-cli--size (value)
  "Parse b13726's decimal M/G size syntax VALUE into bytes."
  (unless (and (> (length value) 0) (memq (aref value (1- (length value))) '(?M ?G)))
    (error "gguf-split: supported units are M or G, got %s" value))
  (unless (string-match "\\`[ \t]*\\([+-]?[0-9]+\\)" value)
    (error "gguf-split: size must be a positive value"))
  (let ((number (string-to-number (match-string 1 value)))
        (unit (aref value (1- (length value)))))
    (when (<= number 0) (error "gguf-split: size must be positive"))
    (* number (if (= unit ?M) 1000000 1000000000))))

(defun nl-llm-gguf-cli-set-metadata (file key value &optional dry-run force)
  "Set simple metadata KEY to VALUE in FILE, matching gguf_set_metadata.py.
DRY-RUN avoids writing; FORCE bypasses the reference confirmation prompt."
  (let* ((gguf (nl-llm-gguf-open file))
         (type (gethash key (nl-llm-gguf-metadata-types gguf)))
         (current (gethash key (nl-llm-gguf-metadata gguf)))
         (new-value nil))
    (unless (and type (<= type 12) (not (= type 9)))
      (error "gguf-set-metadata: unsupported or missing key %s" key))
    (setq new-value
          (cond
           ((= type 7)
            (let ((lower (downcase value)))
              (cond ((member lower '("true" "1")) t)
                    ((member lower '("false" "0" "")) nil)
                    (t (error "gguf-set-metadata: invalid boolean %s" value)))))
           ((memq type '(0 1 2 3 4 5 10 11))
            (unless (string-match-p "\\`[+-]?[0-9]+\\'" value)
              (error "gguf-set-metadata: invalid integer %s" value))
            (let* ((number (string-to-number value))
                   (bits (aref [8 8 16 16 32 32 0 0 0 0 64 64 0] type))
                   (signed (memq type '(1 3 5 11)))
                   (min-value (if signed (- (ash 1 (1- bits))) 0))
                   (max-value (if signed (1- (ash 1 (1- bits))) (1- (ash 1 bits)))))
              (unless (and (>= number min-value) (<= number max-value))
                (error "gguf-set-metadata: integer out of range for type %d" type))
              number))
           ((memq type '(6 12))
            (let ((lower (downcase value)))
              (cond ((member lower '("inf" "+inf" "infinity" "+infinity")) 1.0e+INF)
                    ((member lower '("-inf" "-infinity")) -1.0e+INF)
                    ((string-prefix-p "nan" lower) 0.0e+NaN)
                    ((string-match-p "\\`[+-]?\\(?:[0-9]+\\(?:\\.[0-9]*\\)?\\|\\.[0-9]+\\)\\(?:[eE][+-]?[0-9]+\\)?\\'" value)
                     (string-to-number value))
                    (t (error "gguf-set-metadata: invalid float %s" value)))))
           (t (error "gguf-set-metadata: array fields unsupported"))))
    (unless dry-run
      (unless force
        (unless (yes-or-no-p (format "Change %s from %S to %S? " key current new-value))
          (error "gguf-set-metadata: cancelled")))
      (let ((fields nil))
        (dolist (name (nl-llm-gguf-keys gguf))
          (push (if (equal name key)
                    (nl-llm-gguf-write-field key type new-value)
                  (gethash name (nl-llm-gguf-metadata-raw gguf))) fields))
        (nl-llm-gguf-write-records
         file (nl-llm-gguf-version gguf) (nl-llm-gguf-alignment gguf)
         (nreverse fields)
         (mapcar (lambda (name) (nl-llm-gguf-write--tensor-record gguf name))
                 (nl-llm-gguf-tensor-order gguf)))))
    new-value))
(defun nl-llm-gguf-cli--replacement-field (key value)
  "Encode a new-metadata replacement KEY and VALUE."
  (cond
   ((stringp value) (nl-llm-gguf-write-field key 8 value))
   ((integerp value) (nl-llm-gguf-write-field key 4 value))
   ((and (consp value) (eq (car value) :array))
    (nl-llm-gguf-write-field key 9 (cons (cadr value) (cddr value))))
   (t (error "gguf-new-metadata: unsupported replacement for %s" key))))

(defun nl-llm-gguf-cli--replace-alist (items key value)
  "Return ITEMS with KEY replaced or appended as VALUE."
  (append (cl-remove key items :key #'car :test #'equal)
          (list (cons key value))))

(defun nl-llm-gguf-cli--set-chat-template (replacements value)
  "Add chat template VALUE to REPLACEMENTS using b13726 key names."
  (if (stringp value)
      (nl-llm-gguf-cli--replace-alist replacements "tokenizer.chat_template" value)
    (let ((names nil) (default nil))
      (dolist (choice value)
        (let* ((name (or (if (hash-table-p choice) (gethash "name" choice)
                         (cdr (assoc "name" choice))) ""))
               (template (if (hash-table-p choice) (gethash "template" choice)
                           (cdr (assoc "template" choice))))
               (safe (replace-regexp-in-string "[^A-Za-z0-9]" "_" name)))
          (when (and (not (string-empty-p name)) (stringp template))
            (if (equal name "default")
                (setq default template)
              (setq replacements
                    (nl-llm-gguf-cli--replace-alist
                     replacements (concat "tokenizer.chat_template." safe) template))
              (push safe names)))))
      (when names
        (setq replacements
              (nl-llm-gguf-cli--replace-alist
               replacements "tokenizer.chat_templates"
               (cons :array (cons 8 (nreverse names))))))
      (when default
        (setq replacements
              (nl-llm-gguf-cli--replace-alist
               replacements "tokenizer.chat_template" default)))
      replacements)))

(defun nl-llm-gguf-cli--special-key (name)
  "Return tokenizer metadata key for special-token NAME."
  (cdr (assoc name '(("bos" . "tokenizer.ggml.bos_token_id")
                     ("eos" . "tokenizer.ggml.eos_token_id")
                     ("unk" . "tokenizer.ggml.unknown_token_id")
                     ("seperator" . "tokenizer.ggml.seperator_token_id")
                     ("pad" . "tokenizer.ggml.padding_token_id")
                     ("mask" . "tokenizer.ggml.mask_token_id")
                     ("eot" . "tokenizer.ggml.eot_token_id")
                     ("eom" . "tokenizer.ggml.eom_token_id")
                     ("fim_pre" . "tokenizer.ggml.fim_pre_token_id")
                     ("fim_suf" . "tokenizer.ggml.fim_suf_token_id")
                     ("fim_mid" . "tokenizer.ggml.fim_mid_token_id")
                     ("fim_pad" . "tokenizer.ggml.fim_pad_token_id")
                     ("fim_rep" . "tokenizer.ggml.fim_rep_token_id")
                     ("fim_sep" . "tokenizer.ggml.fim_sep_token_id")
                     ("prefix" . "tokenizer.ggml.prefix_token_id")
                     ("suffix" . "tokenizer.ggml.suffix_token_id")
                     ("middle" . "tokenizer.ggml.middle_token_id")))))

(defun nl-llm-gguf-cli--special-token-id (input name token by-id)
  "Resolve special token NAME and TOKEN from INPUT; BY-ID selects numeric ids."
  (let* ((key (or (nl-llm-gguf-cli--special-key name)
                  (error "gguf-new-metadata: unknown special token %s" name)))
         (gguf (nl-llm-gguf-open input))
         (tokens (nl-llm-gguf-get gguf "tokenizer.ggml.tokens")))
    (unless (vectorp tokens) (error "gguf-new-metadata: input has no token list"))
    (let ((id (if by-id
                  (progn
                    (unless (string-match-p "\\`[0-9]+\\'" token)
                      (error "gguf-new-metadata: invalid token id %s" token))
                    (string-to-number token))
                (or (cl-position token tokens :test #'equal)
                    (error "gguf-new-metadata: token not found: %s" token)))))
      (unless (< id (length tokens)) (error "gguf-new-metadata: token id outside list"))
      (cons key id))))

(defun nl-llm-gguf-cli-new-metadata (input output replacements removals &optional force)
  "Copy INPUT to OUTPUT with string REPLACEMENTS and removed REMOVALS.
REPLACEMENTS is an alist of metadata key to string value."
  (when (equal (expand-file-name input) (expand-file-name output))
    (error "gguf-new-metadata: input and output must differ"))
  (when (and (file-exists-p output) (not force))
    (error "gguf-new-metadata: output exists"))
  (when (file-exists-p output) (delete-file output))
  (let* ((gguf (nl-llm-gguf-open input))
         (architecture (nl-llm-gguf-get gguf "general.architecture"))
         (remaining (copy-tree replacements))
         (fields (list (nl-llm-gguf-write-field "general.architecture" 8 architecture))))
    (dolist (key (nl-llm-gguf-keys gguf))
      (unless (or (equal key "general.architecture")
                  (string-prefix-p "GGUF." key)
                  (member key removals)
                  (and (assoc "tokenizer.chat_template" replacements)
                       (string-prefix-p "tokenizer.chat_template" key)))
        (let ((replacement (assoc key remaining)))
          (if replacement
              (progn
                (setq fields (append fields (list (nl-llm-gguf-cli--replacement-field key (cdr replacement)))))
                (setq remaining (delq replacement remaining)))
            (setq fields (append fields (list (gethash key (nl-llm-gguf-metadata-raw gguf)))))))))
    (dolist (replacement remaining)
      (setq fields (append fields (list (nl-llm-gguf-cli--replacement-field (car replacement) (cdr replacement))))))
    (nl-llm-gguf-write-records
     output (nl-llm-gguf-version gguf) (nl-llm-gguf-alignment gguf) fields
     (mapcar (lambda (name) (nl-llm-gguf-write--tensor-record gguf name))
             (nl-llm-gguf-tensor-order gguf))
     (if (nl-llm-gguf-tensor-order gguf) t 'no-pad))))

(defun nl-llm-gguf-cli--uuid-from-sha1 (hex)
  "Render UUID v5 from SHA1 hex digest HEX, per gguf_hash.py."
  (let ((bytes (make-vector 16 0)))
    (dotimes (i 16) (aset bytes i (string-to-number (substring hex (* i 2) (+ (* i 2) 2)) 16)))
    (aset bytes 6 (logior #x50 (logand #x0f (aref bytes 6))))
    (aset bytes 8 (logior #x80 (logand #x3f (aref bytes 8))))
    (format "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x"
            (aref bytes 0) (aref bytes 1) (aref bytes 2) (aref bytes 3)
            (aref bytes 4) (aref bytes 5) (aref bytes 6) (aref bytes 7)
            (aref bytes 8) (aref bytes 9) (aref bytes 10) (aref bytes 11)
            (aref bytes 12) (aref bytes 13) (aref bytes 14) (aref bytes 15))))

(defun nl-llm-gguf-cli-hash (file &optional no-layer)
  "Print b13726 gguf_hash.py tensor hashes for FILE."
  (let* ((gguf (nl-llm-gguf-open file))
         (names (cl-remove-if
                 (lambda (name)
                   (or (string-suffix-p ".attention.masked_bias" name)
                       (string-suffix-p ".attention.bias" name)
                       (string-suffix-p ".rotary_emb.inv_freq" name)))
                 (nl-llm-gguf-tensor-order gguf)))
         (aggregate (with-temp-buffer
                      (set-buffer-multibyte nil)
                      (dolist (name names)
                        (let* ((tensor (nl-llm-gguf-tensor gguf name))
                               (offset 0) (total (plist-get tensor :bytes)))
                          (while (< offset total)
                            (let ((count (min (* 1024 1024) (- total offset))))
                              (insert (nl-llm-gguf-tensor-string gguf name offset count))
                              (setq offset (+ offset count))))))
                      (buffer-string)))
         (sha1 (secure-hash 'sha1 aggregate))
         (sha256 (secure-hash 'sha256 aggregate))
(uuid-data (concat (unibyte-string #xef #x00 #x12 #x06 #xda #xdc #x5f #x6d #xa1 #x5f #x33 #x59 #xe5 #x77 #xd4 #xe5) aggregate)))
    (unless no-layer
      (dolist (name names)
        (let ((data (nl-llm-gguf-tensor-string gguf name)))
          (princ (format "sha1      %s  %s:%s\n" (secure-hash 'sha1 data) file name))
          (princ (format "sha256    %s  %s:%s\n" (secure-hash 'sha256 data) file name)))))
    (princ (format "sha1      %s  %s\n" sha1 file))
    (princ (format "sha256    %s  %s\n" sha256 file))
    (princ (format "uuid      %s  %s\n"
                   (nl-llm-gguf-cli--uuid-from-sha1 (secure-hash 'sha1 uuid-data)) file))))

(defconst nl-llm-gguf-cli--value-type-names
  ["UINT8" "INT8" "UINT16" "INT16" "UINT32" "INT32" "FLOAT32"
   "BOOL" "STRING" "ARRAY" "UINT64" "INT64" "FLOAT64"]
  "Names from b13726 GGUFValueType.")

(defconst nl-llm-gguf-cli--tensor-type-names
  '((0 . "F32") (1 . "F16") (2 . "Q4_0") (3 . "Q4_1") (6 . "Q5_0")
    (7 . "Q5_1") (8 . "Q8_0") (9 . "Q8_1") (10 . "Q2_K") (11 . "Q3_K")
    (12 . "Q4_K") (13 . "Q5_K") (14 . "Q6_K") (15 . "Q8_K")
    (16 . "IQ2_XXS") (17 . "IQ2_XS") (18 . "IQ3_XXS") (19 . "IQ1_S")
    (20 . "IQ4_NL") (21 . "IQ3_S") (22 . "IQ2_S") (23 . "IQ4_XS")
    (24 . "I8") (25 . "I16") (26 . "I32") (27 . "I64") (28 . "F64")
    (29 . "IQ1_M") (30 . "BF16") (34 . "TQ1_0") (35 . "TQ2_0")
    (39 . "MXFP4") (40 . "NVFP4") (41 . "Q1_0") (42 . "Q2_0")
    (43 . "F8_E4M3") (143 . "PTQ1_0"))
  "Names from b13726 GGMLQuantizationType.")

(defun nl-llm-gguf-cli--json-object (&rest pairs)
  "Build a JSON object hash table from alternating key/value PAIRS."
  (let ((object (make-hash-table :test 'equal)))
    (while pairs (puthash (pop pairs) (pop pairs) object))
    object))

(defun nl-llm-gguf-cli--py-repr (value)
  "Render scalar VALUE like Python repr for the simple dump output."
  (cond ((eq value :json-false) "False")
        ((eq value t) "True")
        ((stringp value)
         (concat "'" (replace-regexp-in-string
                      "'" "\\\\'"
                      (replace-regexp-in-string
                       "\\\\" "\\\\\\\\"
                       (replace-regexp-in-string "\n" "\\\\n" value t t) t t)) "'"))
        (t (format "%s" value))))

(defun nl-llm-gguf-cli--py-list (values &optional limit)
  "Render VALUES like Python list repr, with optional item LIMIT."
  (let* ((items (if (vectorp values) (append values nil) values))
         (shown (if limit (cl-subseq items 0 (min limit (length items))) items))
         (body (mapconcat #'nl-llm-gguf-cli--py-repr shown ", ")))
    (concat "[" body (if (and limit (> (length items) limit)) ", ...]" "]"))))

(defun nl-llm-gguf-cli-dump-text (file &optional no-tensors)
  "Print b13726 `gguf_dump.py' default text output for FILE."
  (let* ((gguf (nl-llm-gguf-open file))
         (keys (nl-llm-gguf-keys gguf))
         (field-count (+ 3 (length keys))))
    (princ "* File is LITTLE endian, script is running on a LITTLE endian host.\n")
    (princ (format "* Dumping %d key/value pair(s)\n" field-count))
    (princ (format "  %5d: %-10s | %8d | %s = %d\n"
                   1 "UINT32" 1 "GGUF.version" (nl-llm-gguf-version gguf)))
    (princ (format "  %5d: %-10s | %8d | %s = %d\n"
                   2 "UINT64" 1 "GGUF.tensor_count" (length (nl-llm-gguf-tensor-order gguf))))
    (princ (format "  %5d: %-10s | %8d | %s = %d\n"
                   3 "UINT64" 1 "GGUF.kv_count" (length keys)))
    (let ((index 4))
      (dolist (key keys)
        (let* ((type (gethash key (nl-llm-gguf-metadata-types gguf)))
               (array (= type 9))
               (subtype (and array (nth 1 (gethash key (nl-llm-gguf-metadata gguf)))))
               (name (aref nl-llm-gguf-cli--value-type-names
                           (if array subtype type)))
               (pretty (if array (format "[%s]" name) name))
               (value (nl-llm-gguf-get gguf key))
               (display-value
                (if (and array (= subtype 7))
                    (vconcat (mapcar (lambda (item) (if item item :json-false))
                                     (if (vectorp value) (append value nil) value))) value))
               (shown (if (and (not array) (= type 8) (> (length value) 60))
                          (concat (substring value 0 57) "...") value))
               (count (if array (length value) 1)))
          (princ (format "  %5d: %-10s | %8d | %s" index pretty count key))
          (cond
           ((and array (<= (length value) 6))
            (princ (format " = %s" (nl-llm-gguf-cli--py-list display-value))))
           (array (princ (format " = %s" (nl-llm-gguf-cli--py-list display-value 6))))
           ((= type 8) (princ (format " = %s" (nl-llm-gguf-cli--py-repr shown))))
           ((= type 7) (princ (format " = %s" (nl-llm-gguf-cli--py-repr
                                                (if value t :json-false)))))
           (t (princ (format " = %s" value))))
          (princ "\n")
          (setq index (1+ index)))))
    (unless no-tensors
      (princ (format "* Dumping %d tensor(s)\n" (length (nl-llm-gguf-tensor-order gguf))))
      (let ((index 1))
        (dolist (name (nl-llm-gguf-tensor-order gguf))
          (let* ((tensor (nl-llm-gguf-tensor gguf name))
                 (dims (append (plist-get tensor :dims) nil))
                 (count (cl-reduce #'* dims :initial-value 1))
                 (padded (append dims (make-list (- 4 (length dims)) 1)))
                 (dimensions (mapconcat (lambda (dim) (format "%5d" dim)) padded ", "))
                 (type (or (cdr (assq (plist-get tensor :type)
                                      nl-llm-gguf-cli--tensor-type-names)) "UNKNOWN")))
            (princ (format "  %5d: %10d | %s | %-7s | %s\n"
                           index count dimensions type name))
            (setq index (1+ index))))))))

(defun nl-llm-gguf-cli-dump-json (file &optional full-arrays no-tensors)
  "Print the b13726 `gguf_dump.py --json' representation of FILE."
  (let* ((gguf (nl-llm-gguf-open file))
         (result (nl-llm-gguf-cli--json-object
                  "filename" file "endian" "LITTLE"
                  "metadata" (make-hash-table :test 'equal)
                  "tensors" (make-hash-table :test 'equal)))
         (metadata (gethash "metadata" result))
         (tensors (gethash "tensors" result))
         (offset 24) (index 3))
    (puthash "GGUF.version"
             (nl-llm-gguf-cli--json-object "index" 0 "type" "UINT32" "offset" 4
                                            "value" (nl-llm-gguf-version gguf)) metadata)
    (puthash "GGUF.tensor_count"
             (nl-llm-gguf-cli--json-object "index" 1 "type" "UINT64" "offset" 8
                                            "value" (length (nl-llm-gguf-tensor-order gguf))) metadata)
    (puthash "GGUF.kv_count"
             (nl-llm-gguf-cli--json-object "index" 2 "type" "UINT64" "offset" 16
                                            "value" (length (nl-llm-gguf-keys gguf))) metadata)
    (dolist (key (nl-llm-gguf-keys gguf))
      (let* ((type (gethash key (nl-llm-gguf-metadata-types gguf)))
             (field (nl-llm-gguf-cli--json-object
                     "index" index "type" (aref nl-llm-gguf-cli--value-type-names type)
                     "offset" offset)))
        (if (= type 9)
            (let* ((raw (gethash key (nl-llm-gguf-metadata gguf)))
                   (subtype (nth 1 raw)))
              (puthash "array_types" (vector (aref nl-llm-gguf-cli--value-type-names subtype)) field)
              (when full-arrays
                (let ((value (nl-llm-gguf-get gguf key)))
                  (when (= subtype 7)
                    (setq value (vconcat (mapcar (lambda (item) (if item item :json-false))
                                                 (if (vectorp value) (append value nil) value)))))
                  (puthash "value" value field))))
          (let ((value (nl-llm-gguf-get gguf key)))
            (when (and (= type 7) (null value)) (setq value :json-false))
            (puthash "value" value field)))
        (puthash key field metadata)
        (setq offset (+ offset (length (gethash key (nl-llm-gguf-metadata-raw gguf))))
              index (1+ index))))
    (unless no-tensors
      (setq index 0)
      (dolist (name (nl-llm-gguf-tensor-order gguf))
        (let* ((tensor (nl-llm-gguf-tensor gguf name))
               (type (plist-get tensor :type))
               (field (nl-llm-gguf-cli--json-object
                       "index" index "shape" (plist-get tensor :dims)
                       "type" (or (cdr (assq type nl-llm-gguf-cli--tensor-type-names)) "UNKNOWN")
                       "offset" (plist-get tensor :header-offset))))
          (puthash name field tensors)
          (setq index (1+ index)))))
    (princ (json-encode result))))

(defun nl-llm-gguf-cli--markdown-table (headers rows)
  "Render Markdown table HEADERS and ROWS like b13726 gguf_dump.py."
  (let* ((widths (cl-mapcar (lambda (header index)
                           (max (+ 2 (length (car header)))
                                (apply #'max 0 (mapcar (lambda (row)
                                                        (+ 2 (length (format "%s" (nth index row))))) rows))))
                         headers (number-sequence 0 (1- (length headers)))))
         (line (lambda (values separator)
                 (concat "|" (mapconcat #'identity
                                          (cl-mapcar (lambda (value pair)
                                                       (let* ((text (format "%s" value))
                                                              (width (car pair)) (align (cdr pair)))
                                                         (cond ((eq separator 'dash)
                                                                (cond ((eq align 'right) (concat (make-string (1- width) ?-) ":"))
                                                                      ((eq align 'center) (concat ":" (make-string (- width 2) ?-) ":"))
                                                                      ((eq align 'left) (concat ":" (make-string (1- width) ?-)))
                                                                      (t (make-string width ?-))))
                                                               ((eq align 'right) (concat (make-string (max 0 (- width (length text) 1)) ? ) text " "))
                                                               ((eq align 'center) (let ((pad (- width (length text))))
                                                                                     (concat (make-string (/ pad 2) ? ) text (make-string (- pad (/ pad 2)) ? ))))
                                                               (t (concat " " text (make-string (max 0 (- width (length text) 1)) ? ))))))
                                                     values (cl-mapcar #'cons widths (mapcar #'cdr headers))) "|") "|"))))
    (concat (funcall line (mapcar #'car headers) nil) "\n"
            (funcall line (mapcar (lambda (_) "") headers) 'dash) "\n"
            (mapconcat (lambda (row) (funcall line row nil)) rows "\n")
            (if rows "\n" ""))))

(defun nl-llm-gguf-cli--element-count (count)
  "Render COUNT using b13726's rounded tensor count notation."
  (cond ((> count 1e15) (format "~%dQ" (round (* count 1e-15))))
        ((> count 1e12) (format "~%dT" (round (* count 1e-12))))
        ((> count 1e9) (format "~%dB" (round (* count 1e-9))))
        ((> count 1e6) (format "~%dM" (round (* count 1e-6))))
        ((> count 1e3) (format "~%dK" (round (* count 1e-3))))
        (t (format "%d" count))))

(defun nl-llm-gguf-cli--tensor-group (name)
  "Return b13726 Markdown group for tensor NAME."
  (let ((parts (split-string name "\\.")))
    (cond ((equal (car parts) "blk") (string-join (cl-subseq parts 0 (min 2 (length parts))) "."))
          ((member (car parts) '("enc" "dec"))
           (if (equal (cadr parts) "blk")
               (string-join (cl-subseq parts 0 (min 3 (length parts))) ".")
             (car parts)))
          (t "base"))))

(defun nl-llm-gguf-cli--human-tensor-name (name)
  "Expand common standardized components in tensor NAME."
  (let ((map '(("token_embd" . "Token Embedding") ("pos_embd" . "Position Embedding")
               ("output_norm" . "Output Normalization") ("output" . "Output")
               ("attn_norm" . "Attention Normalization") ("attn_norm_2" . "Attention Normalization")
               ("attn_qkv" . "Attention Query-Key-Value") ("attn_q" . "Attention Query")
               ("attn_k" . "Attention Key") ("attn_v" . "Attention Value")
               ("attn_output" . "Attention Output") ("ffn_norm" . "Feed-Forward Network Normalization")
               ("ffn_up" . "Feed-Forward Network \"Up\"") ("ffn_gate" . "Feed-Forward Network \"Gate\"")
               ("ffn_down" . "Feed-Forward Network \"Down\"") ("ffn_gate_inp" . "Expert-Routing Layer For The Feed-Forward Network In Mixture Of Expert Models")
               ("ffn_gate_exp" . "Feed-Forward Network \"Gate\" Layer Per Expert In Mixture Of Expert Models")
               ("ffn_down_exp" . "Feed-Forward Network \"Down\" Layer Per Expert In Mixture Of Expert Models")
               ("ffn_up_exp" . "Feed-Forward Network \"Up\" Layer Per Expert In Mixture Of Expert Models")
               ("blk" . "Block") ("enc" . "Encoder") ("dec" . "Decoder"))))
    (mapconcat (lambda (part)
                 (or (cdr (assoc-string part map)) (capitalize part)))
               (split-string (replace-regexp-in-string "\\.weight" ".(W)"
                                                       (replace-regexp-in-string "\\.bias" ".(B)" name) t t) "\\.") " ")))

(defun nl-llm-gguf-cli-dump-markdown (file &optional no-tensors)
  "Print b13726 `gguf_dump.py --markdown' output for FILE."
  (let* ((gguf (nl-llm-gguf-open file)) (keys (nl-llm-gguf-keys gguf)) (rows nil))
    (princ (format "# %s - GGUF Internal File Dump\n\n- Endian: LITTLE endian\n\n## Key Value Metadata Store\n\nThere are %d key-value pairs in this file\n\n"
                   file (+ 3 (length keys))))
    (dolist (key keys)
      (let* ((type (gethash key (nl-llm-gguf-metadata-types gguf)))
             (raw (gethash key (nl-llm-gguf-metadata gguf)))
             (array (= type 9)) (subtype (and array (nth 1 raw)))
             (value (nl-llm-gguf-get gguf key))
             (count (if array (length value) 1))
             (pretty (if array (format "[%s]" (aref nl-llm-gguf-cli--value-type-names subtype))
                       (aref nl-llm-gguf-cli--value-type-names type)))
             (shown (cond
                     ((and (not array) (= type 8))
                      (let ((s value))
                        (concat "`" (if (> (length s) 60)
                                         (concat (substring s 0 30) "..." (substring s (- (length s) 30))) s) "`")))
                     ((and array (= subtype 8))
                      (concat "[ " (mapconcat (lambda (s) (concat "`" s "`"))
                                              (cl-subseq (append value nil) 0 (min 5 count)) ", ")
                              (if (> count 5) ", ... ]" " ]")))
                     (array (let ((items (append value nil)))
                              (format "[ %s%s ]" (mapconcat (lambda (x) (format "%s" x))
                                                           (cl-subseq (if (= subtype 7)
                                                                          (mapcar (lambda (x) (if x "True" "False")) items)
                                                                        items)
                                                                      0 (min 7 count)) ", ")
                                      (if (> count 7) ", ..." ""))))
                     ((= type 7) (if value "True" "False"))
                     (t (format "%s" value)))))
        (push (list (+ 4 (length rows)) pretty count key shown) rows)))
    (setq rows
          (append (list (list 1 "UINT32" 1 "GGUF.version" (nl-llm-gguf-version gguf))
                        (list 2 "UINT64" 1 "GGUF.tensor_count" (length (nl-llm-gguf-tensor-order gguf)))
                        (list 3 "UINT64" 1 "GGUF.kv_count" (length keys)))
                  (nreverse rows)))
    (princ (nl-llm-gguf-cli--markdown-table
            '(("POS" . right) ("TYPE" . left) ("Count" . right) ("Key" . left) ("Value" . left)) rows))
    (let ((all-elements 0) (all-bytes 0) (groups (make-hash-table :test 'equal)) (group-order nil))
      (unless no-tensors
        (princ "\n")
        (dolist (name (nl-llm-gguf-tensor-order gguf))
          (let* ((tensor (nl-llm-gguf-tensor gguf name))
                 (group (nl-llm-gguf-cli--tensor-group name))
                 (elements (cl-reduce #'* (append (plist-get tensor :dims) nil) :initial-value 1)))
            (unless (gethash group groups)
              (puthash group nil groups)
              (setq group-order (append group-order (list group))))
            (puthash group (append (gethash group groups) (list (cons name tensor))) groups)
            (setq all-elements (+ all-elements elements))))
        (princ (format "## Tensors Overview %s Elements\n\nTotal number of elements in all tensors: %d Elements\n\n"
                       (nl-llm-gguf-cli--element-count all-elements) all-elements))
        (dolist (group group-order)
          (let ((members (gethash group groups)) (elements 0))
            (dolist (entry members)
              (setq elements (+ elements (cl-reduce #'* (append (plist-get (cdr entry) :dims) nil) :initial-value 1))))
            (princ (format "- [%s Tensor Group - %s Elements](#%s)\n"
                           (nl-llm-gguf-cli--human-tensor-name group)
                           (nl-llm-gguf-cli--element-count elements)
                           (replace-regexp-in-string "\\." "_" group)))))
        (princ "\n### Tensor Data Offset\n\nThis table contains the offset and data segment relative to start of file\n\n")
        (let ((offset-rows nil) (index 0))
          (dolist (name (nl-llm-gguf-tensor-order gguf))
            (let ((tensor (nl-llm-gguf-tensor gguf name)))
              (push (list index name (format "%#16x" (+ (nl-llm-gguf-data-at gguf)
                                                         (plist-get tensor :offset)))
                          (format "%#16x" (plist-get tensor :bytes))) offset-rows)
              (setq index (1+ index))))
          (princ (nl-llm-gguf-cli--markdown-table
                  '(("T_ID" . right) ("Tensor Layer Name" . left)
                    ("Data Offset (B)" . right) ("Data Size (B)" . right))
                  (nreverse offset-rows)))
          (princ "\n"))
        (dolist (group group-order)
          (let* ((members (gethash group groups)) (group-elements 0) (group-bytes 0) (rows nil))
            (dolist (entry members)
              (let* ((tensor (cdr entry)) (dims (append (plist-get tensor :dims) nil))
                     (elements (cl-reduce #'* dims :initial-value 1)))
                (setq group-elements (+ group-elements elements)
                      group-bytes (+ group-bytes (plist-get tensor :bytes)))))
            (princ (format "### <a name=\"%s\">%s Tensor Group : %s Elements</a>\n\n"
                           (replace-regexp-in-string "\\." "_" group)
                           (nl-llm-gguf-cli--human-tensor-name group)
                           (nl-llm-gguf-cli--element-count group-elements)))
            (dolist (entry members)
              (let* ((name (car entry)) (tensor (cdr entry))
                     (dims (append (plist-get tensor :dims) nil))
                     (elements (cl-reduce #'* dims :initial-value 1))
                     (type (or (cdr (assq (plist-get tensor :type) nl-llm-gguf-cli--tensor-type-names)) "UNKNOWN"))
                     (bpw (if (> elements 0) (/ (* 8.0 (plist-get tensor :bytes)) elements) 0.0)))
                (setq dims (append dims (make-list (- 4 (length dims)) 1)))
                (push (list (or (cl-position name (nl-llm-gguf-tensor-order gguf) :test #'equal) 0)
                            name (nl-llm-gguf-cli--human-tensor-name name)
                            (format "(%s) %d" (nl-llm-gguf-cli--element-count elements) elements)
                            (mapconcat #'number-to-string dims " x ") type (format "%.4f" bpw)) rows)))
            (setq rows (nreverse rows))
            (princ (nl-llm-gguf-cli--markdown-table
                    '(("T_ID" . right) ("Tensor Layer Name" . left)
                      ("Human Friendly Tensor Layer Name" . left) ("Elements" . left)
                      ("Shape" . left) ("Type" . left) ("BPW" . right)) rows))
            (princ (format "\n- Total elements in %s: (%4s) %d\n- Percentage of total elements: %.2f%%\n- Bits per Weight (BPW) for %s: %.4f bits\n\n\n"
                           group (nl-llm-gguf-cli--element-count group-elements) group-elements
                           (if (> all-elements 0) (* 100.0 (/ (float group-elements) all-elements)) 0.0)
                           group (if (> group-elements 0) (/ (* 8.0 group-bytes) group-elements) 0.0)))
            (setq all-bytes (+ all-bytes group-bytes)))))
      (if (> all-elements 0)
          (princ (format "Total BPW for %s: %.4f bits\n" (file-name-nondirectory file)
                         (/ (* 8.0 all-bytes) all-elements)))
        (princ (format "%sTotal BPW for %s: undefined (no elements)\n"
                       (if no-tensors "\n" "") (file-name-nondirectory file)))))))

(defun nl-llm-gguf-cli--hf-varint (bytes position)
  "Read a protobuf varint from unibyte BYTES at POSITION."
  (let ((value 0) (shift 0) (cursor position) (done nil))
    (while (not done)
      (when (>= cursor (length bytes)) (error "gguf-hf: truncated protobuf varint"))
      (let ((byte (aref bytes cursor)))
        (setq cursor (1+ cursor)
              value (logior value (ash (logand byte 127) shift)))
        (if (= 0 (logand byte 128)) (setq done t) (setq shift (+ shift 7)))
        (when (> shift 63) (error "gguf-hf: excessive protobuf varint"))))
    (cons value cursor)))

(defun nl-llm-gguf-cli--hf-proto-skip (bytes wire position)
  "Skip one protobuf field with WIRE type in BYTES from POSITION."
  (pcase wire
    (0 (cdr (nl-llm-gguf-cli--hf-varint bytes position)))
    (1 (+ position 8))
    (2 (let* ((length-pair (nl-llm-gguf-cli--hf-varint bytes position))
              (end (+ (cdr length-pair) (car length-pair))))
         (when (> end (length bytes)) (error "gguf-hf: truncated protobuf field"))
         end))
    (5 (+ position 4))
    (_ (error "gguf-hf: unsupported protobuf wire type %d" wire))))

(defun nl-llm-gguf-cli--hf-sp-piece (bytes)
  "Decode a SentencePiece ModelProto piece from BYTES."
  (let ((position 0) (piece "") (score 0.0) (kind 1))
    (while (< position (length bytes))
      (let* ((tag-pair (nl-llm-gguf-cli--hf-varint bytes position))
             (tag (car tag-pair)) (field (ash tag -3)) (wire (logand tag 7)))
        (setq position (cdr tag-pair))
        (cond
         ((and (= field 1) (= wire 2))
          (let* ((length-pair (nl-llm-gguf-cli--hf-varint bytes position))
                 (start (cdr length-pair)) (end (+ start (car length-pair))))
            (when (> end (length bytes)) (error "gguf-hf: truncated SentencePiece text"))
            (setq piece (decode-coding-string (substring bytes start end) 'utf-8 t)
                  position end)))
         ((and (= field 2) (= wire 5))
          (when (> (+ position 4) (length bytes)) (error "gguf-hf: truncated SentencePiece score"))
          (setq score (car (nl-llm-gguf--scalar-bytes bytes position 6))
                position (+ position 4)))
         ((and (= field 3) (= wire 0))
          (let ((type-pair (nl-llm-gguf-cli--hf-varint bytes position)))
            (setq kind (car type-pair) position (cdr type-pair))))
         (t (setq position (nl-llm-gguf-cli--hf-proto-skip bytes wire position))))))
    (list piece score kind)))

(defun nl-llm-gguf-cli--hf-sentencepiece (file)
  "Read SentencePiece FILE into token, score, and type vectors."
  (let ((bytes (nl-llm-gguf--read file 0 (file-attribute-size (file-attributes file))))
        (position 0) (tokens nil) (scores nil) (types nil))
    (while (< position (length bytes))
      (let* ((tag-pair (nl-llm-gguf-cli--hf-varint bytes position))
             (tag (car tag-pair)) (field (ash tag -3)) (wire (logand tag 7)))
        (setq position (cdr tag-pair))
        (if (and (= field 1) (= wire 2))
            (let* ((length-pair (nl-llm-gguf-cli--hf-varint bytes position))
                   (start (cdr length-pair)) (end (+ start (car length-pair))))
              (when (> end (length bytes)) (error "gguf-hf: truncated SentencePiece record"))
              (let ((record (nl-llm-gguf-cli--hf-sp-piece (substring bytes start end))))
                (push (nth 0 record) tokens)
                (push (nth 1 record) scores)
                (push (nth 2 record) types))
              (setq position end))
          (setq position (nl-llm-gguf-cli--hf-proto-skip bytes wire position)))))
    (unless tokens (error "gguf-hf: tokenizer.model contains no pieces"))
    (list (nreverse tokens) (nreverse scores) (nreverse types))))

(defun nl-llm-gguf-cli--hf-json (file)
  "Read JSON FILE as a hash table, or return an empty table if absent."
  (if (file-exists-p file)
      (with-temp-buffer
        (insert-file-contents file)
        (json-parse-buffer :object-type 'hash-table :array-type 'list))
    (make-hash-table :test 'equal)))

(defun nl-llm-gguf-cli--hf-truthy (value)
  "Return whether JSON VALUE is truthy in Python, as used by b13726."
  (not (or (null value) (eq value :null) (eq value :false)
           (and (numberp value) (= value 0))
           (and (stringp value) (= (length value) 0))
           (and (hash-table-p value) (= (hash-table-count value) 0))
           (and (vectorp value) (= (length value) 0)))))

(defun nl-llm-gguf-cli--hf-equal (left right)
  "Return Python-style equality for JSON values LEFT and RIGHT."
  (let ((left-number (cond ((eq left :false) 0) ((eq left t) 1)
                           ((numberp left) left)))
        (right-number (cond ((eq right :false) 0) ((eq right t) 1)
                            ((numberp right) right))))
    (if (and left-number right-number) (= left-number right-number)
      (equal left right))))

(defun nl-llm-gguf-cli--hf-pooling-type (directory)
  "Return b13726 pooling enum for the first Pooling module in DIRECTORY."
  (let* ((modules-file (expand-file-name "modules.json" directory))
         (modules (when (file-exists-p modules-file)
                    (with-temp-buffer
                      (insert-file-contents modules-file)
                      (json-parse-buffer :array-type 'array :object-type 'hash-table))))
         (pooling-path nil) (pooling-found nil))
    (when (vectorp modules)
      (dotimes (index (length modules))
        (let* ((module (aref modules index))
               (type (and (hash-table-p module) (gethash "type" module))))
          (when (and (not pooling-found) (stringp type)
                     (string-suffix-p "Pooling" type))
            (setq pooling-found t
                  pooling-path (gethash "path" module :missing))
            (when (eq pooling-path :missing)
              (error "gguf-hf: pooling module is missing its path"))
            (when (eq pooling-path :null)
              (setq pooling-path nil))))))
    (if (not (null pooling-path))
        (let* ((pooling (nl-llm-gguf-cli--hf-json
                         (expand-file-name "config.json"
                                           (expand-file-name pooling-path directory))))
               (mode (gethash "pooling_mode" pooling)))
          (cond ((nl-llm-gguf-cli--hf-truthy (gethash "pooling_mode_mean_tokens" pooling)) 1)
                ((nl-llm-gguf-cli--hf-truthy (gethash "pooling_mode_cls_token" pooling)) 2)
                ((nl-llm-gguf-cli--hf-truthy (gethash "pooling_mode_lasttoken" pooling)) 3)
                ((equal mode "mean") 1)
                ((equal mode "cls") 2)
                ((equal mode "lasttoken") 3)
                (t (error "gguf-hf: only MEAN, CLS, and LAST pooling types supported"))))
      (let* ((file (expand-file-name "embedding_config.json" directory))
             (pooling (if (file-exists-p file)
                          (gethash "pooling" (nl-llm-gguf-cli--hf-json file) :missing)
                        :missing)))
        (cond ((memq pooling '(:missing :null)) nil)
              ((equal pooling "last_token") 3)
              (t (error "gguf-hf: unsupported embedding_config.json pooling %S" pooling)))))))

(defun nl-llm-gguf-cli--hf-token-content (value)
  "Return the textual content of a Hugging Face special token VALUE."
  (cond ((stringp value) value)
        ((hash-table-p value) (gethash "content" value))
        (t nil)))

(defun nl-llm-gguf-cli--hf-added-vocabulary (directory tokens scores types vocab-size)
  "Apply b13726 SentencePiece padding and added token files in DIRECTORY."
  (let* ((tokens (vconcat tokens)) (scores (vconcat scores)) (types (vconcat types))
         (model-size (length tokens)))
    (when (numberp vocab-size)
      (setq tokens (if (< model-size vocab-size)
                       (vconcat tokens (cl-loop for id from model-size below vocab-size
                                               collect (format "[PAD%d]" id)))
                     (cl-subseq tokens 0 (min model-size vocab-size)))
            scores (if (< model-size vocab-size)
                       (vconcat scores (make-vector (- vocab-size model-size) -10000.0))
                     (cl-subseq scores 0 (min model-size vocab-size)))
            types (if (< model-size vocab-size)
                      (vconcat types (make-vector (- vocab-size model-size) 5))
                    (cl-subseq types 0 (min model-size vocab-size)))))
    (let ((added (nl-llm-gguf-cli--hf-json (expand-file-name "added_tokens.json" directory))))
      (when (hash-table-p added)
        (maphash (lambda (token id)
                   (when (and (integerp id) (<= 0 id) (< id (length tokens)))
                     (aset tokens id token) (aset scores id -1000.0) (aset types id 4)))
                 added)))
    (let ((decoder (gethash "added_tokens_decoder"
                            (nl-llm-gguf-cli--hf-json
                             (expand-file-name "tokenizer_config.json" directory)))))
      (when (hash-table-p decoder)
        (maphash
         (lambda (id-string entry)
           (let* ((id (string-to-number id-string))
                  (token (and (hash-table-p entry) (gethash "content" entry)))
                  (special (and (hash-table-p entry) (gethash "special" entry))))
             (when (and (stringp token) (<= 0 id) (< id (length tokens)))
               (let ((control (or (nl-llm-gguf-cli--hf-truthy special)
                                  (and (string-prefix-p "<|" token)
                                       (string-suffix-p "|>" token)))))
                 (aset tokens id (if control token
                                   (replace-regexp-in-string "▁" " " token t t)))
                 (aset scores id -1000.0)
                 (aset types id (if control 3 4))))))
         decoder)))
    (list tokens scores types)))

(defun nl-llm-gguf-cli--hf-add (records key type value)
  "Append a typed metadata field to ordered RECORDS."
  (append records (list (list key type value))))

(defun nl-llm-gguf-cli--hf-f32 (value)
  "Round VALUE to binary32 and return that rounded value as an Elisp float."
  (cond ((and (floatp value) (= value 1.0e+INF)) value)
        ((and (floatp value) (= value -1.0e+INF)) value)
        (t
         (let* ((bits (nl-llm-gguf-write--float-bits value 32))
                (sign (if (/= 0 (logand bits #x80000000)) -1.0 1.0))
                (exponent (logand (ash bits -23) 255))
                (fraction (logand bits #x7fffff)))
           (cond ((= exponent 255)
                  (if (= fraction 0) (* sign 1.0e+INF) (sqrt -1.0)))
                 ((= exponent 0) (* sign fraction (expt 2.0 -149)))
                 (t (* sign (+ 1.0 (/ fraction 8388608.0))
                       (expt 2.0 (- exponent 127)))))))))

(defun nl-llm-gguf-cli--hf-f32+ (left right)
  "Add LEFT and RIGHT with binary32 rounding."
  (nl-llm-gguf-cli--hf-f32 (+ left right)))

(defun nl-llm-gguf-cli--hf-f32- (left right)
  "Subtract RIGHT from LEFT with binary32 rounding."
  (nl-llm-gguf-cli--hf-f32 (- left right)))

(defun nl-llm-gguf-cli--hf-f32* (left right)
  "Multiply LEFT and RIGHT with binary32 rounding."
  (nl-llm-gguf-cli--hf-f32 (* left right)))

(defun nl-llm-gguf-cli--hf-f32/ (left right)
  "Divide LEFT by RIGHT with binary32 rounding."
  (nl-llm-gguf-cli--hf-f32 (/ left right)))

(defun nl-llm-gguf-cli--hf-polynomial-f32 (coefficients value)
  "Evaluate COEFFICIENTS by Horner's method at VALUE in binary32."
  (let ((result (car coefficients)))
    (dolist (coefficient (cdr coefficients) result)
      (setq result
            (nl-llm-gguf-cli--hf-f32+
             (nl-llm-gguf-cli--hf-f32* result value) coefficient)))))

(defun nl-llm-gguf-cli--hf-erf (value)
  "Compute error function VALUE in double precision, rounded to binary32."
  (let ((square (* value value)) (term value) (sum value) (index 1))
    (while (< index 160)
      (setq term (/ (* term (- square)) index)
            sum (+ sum (/ term (+ (* 2 index) 1))))
      (when (< (abs term) 1.0e-18)
        (setq index 160))
      (setq index (1+ index)))
    (nl-llm-gguf-cli--hf-f32 (* sum (/ 2.0 (sqrt float-pi))))))

(defun nl-llm-gguf-cli--hf-erfinv (value)
  "Calculate inverse error function VALUE using PyTorch's float32 algorithm.
The rational approximation and two Newton corrections match ATen's
`calc_erfinv' implementation used by b13726's Gemma3n converter."
  (let* ((y (nl-llm-gguf-cli--hf-f32 value))
         (absolute (abs y))
         (a (mapcar #'nl-llm-gguf-cli--hf-f32
                    '(0.886226899 -1.645349621 0.914624893 -0.140543331)))
         (b (mapcar #'nl-llm-gguf-cli--hf-f32
                    '(-2.118377725 1.442710462 -0.329097515 0.012229801)))
         (c (mapcar #'nl-llm-gguf-cli--hf-f32
                    '(-1.970840454 -1.624906493 3.429567803 1.641345311)))
         (d (mapcar #'nl-llm-gguf-cli--hf-f32 '(3.543889200 1.637067800)))
         (x nil) (z nil))
    (setq x
          (cond
           ((> absolute 1.0) (sqrt -1.0))
           ((= absolute 1.0) (* (if (< y 0) -1.0 1.0) 1.0e+INF))
           ((<= absolute (nl-llm-gguf-cli--hf-f32 0.7))
            (setq z (nl-llm-gguf-cli--hf-f32* y y))
            (nl-llm-gguf-cli--hf-f32/
             (nl-llm-gguf-cli--hf-f32*
              y (nl-llm-gguf-cli--hf-polynomial-f32
                 (list (nth 3 a) (nth 2 a) (nth 1 a) (nth 0 a)) z))
             (nl-llm-gguf-cli--hf-polynomial-f32
              (list (nth 3 b) (nth 2 b) (nth 1 b) (nth 0 b) 1.0) z)))
           (t
            (setq z (nl-llm-gguf-cli--hf-f32
                     (sqrt
                      (- (nl-llm-gguf-cli--hf-f32
                          (log (nl-llm-gguf-cli--hf-f32/
                                (nl-llm-gguf-cli--hf-f32- 1.0 absolute)
                                2.0)))))))
            (nl-llm-gguf-cli--hf-f32/
             (* (if (< y 0) -1.0 1.0)
                (nl-llm-gguf-cli--hf-polynomial-f32
                 (list (nth 3 c) (nth 2 c) (nth 1 c) (nth 0 c)) z))
             (nl-llm-gguf-cli--hf-polynomial-f32
              (list (nth 1 d) (nth 0 d) 1.0) z)))))
    (when (< absolute 1.0)
      (dotimes (_ 2)
        (let ((derivative
               (nl-llm-gguf-cli--hf-f32*
                (nl-llm-gguf-cli--hf-f32*
                 (nl-llm-gguf-cli--hf-f32 2.0)
                 (nl-llm-gguf-cli--hf-f32 0.564189583547756286948079451560772))
                (nl-llm-gguf-cli--hf-f32
                 (exp (- (nl-llm-gguf-cli--hf-f32* x x)))))))
          (setq x
                (nl-llm-gguf-cli--hf-f32-
                 x (nl-llm-gguf-cli--hf-f32/
                    (nl-llm-gguf-cli--hf-f32-
                     (nl-llm-gguf-cli--hf-erf x) y)
                    derivative))))))
    x))

(defun nl-llm-gguf-cli--hf-normal-icdf-f32 (probability)
  "Compute a binary32 N(0,1) inverse CDF approximation for PROBABILITY."
  (let ((p (nl-llm-gguf-cli--hf-f32 probability)))
    (nl-llm-gguf-cli--hf-f32*
     (nl-llm-gguf-cli--hf-erfinv
      (nl-llm-gguf-cli--hf-f32-
       (nl-llm-gguf-cli--hf-f32* 2.0 p) 1.0))
     (nl-llm-gguf-cli--hf-f32 (sqrt 2.0)))))

(defun nl-llm-gguf-cli-hf-metadata (directory output model-name)
  "Write vocab-only HF metadata from DIRECTORY to OUTPUT.
MODEL-NAME sets general.name. Supports Llama, Mistral, Qwen2/3, and Gemma
config families with a SentencePiece tokenizer.model."
  (let* ((raw-config (nl-llm-gguf-cli--hf-json (expand-file-name "config.json" directory)))
         (config (if (member (gethash "model_type" raw-config) '("gemma3" "gemma3n"))
                     (or (gethash "text_config" raw-config) raw-config)
                   raw-config))
         (tokenizer-config (nl-llm-gguf-cli--hf-json (expand-file-name "tokenizer_config.json" directory)))
         (special-map (nl-llm-gguf-cli--hf-json (expand-file-name "special_tokens_map.json" directory)))
         (family (or (gethash "model_type" raw-config) (gethash "model_type" config)))
         (prefix (cond ((member family '("llama" "mistral")) "llama")
                       ((equal family "qwen2_moe") "qwen2moe")
                       ((equal family "qwen3_moe") "qwen3moe")
                       ((member family '("qwen2" "qwen3" "gemma" "gemma2" "gemma3" "gemma3n")) family)
                       (t (error "gguf-hf: unsupported model_type %s" family))))
         (blocks (or (gethash "num_hidden_layers" config)
                     (and (equal family "gemma3n") 35)))
         (sp (if (file-exists-p (expand-file-name "tokenizer.model" directory))
                 (nl-llm-gguf-cli--hf-sentencepiece
                  (expand-file-name "tokenizer.model" directory))
               (if (file-exists-p (expand-file-name "tokenizer.json" directory))
                   (error "NotImplementedError: BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")
                 (error "gguf-hf: missing tokenizer.model"))))
         (vocab-size (gethash "vocab_size" config))
         (added (nl-llm-gguf-cli--hf-added-vocabulary
                 directory (nth 0 sp) (nth 1 sp) (nth 2 sp) vocab-size))
         (tokens (nth 0 added)) (scores (nth 1 added)) (token-types (nth 2 added)) (records nil)
         (head-count (or (gethash "num_attention_heads" config)
                         (and (member family '("gemma3" "gemma3n")) 8)))
         (head-dim (or (and (numberp (gethash "head_dim" config)) (gethash "head_dim" config))
                       (and (member family '("gemma3" "gemma3n")) 256)
                       (and (numberp head-count) (numberp (gethash "hidden_size" config))
                            (/ (gethash "hidden_size" config) head-count))))
         (kv-count (or (and (numberp (gethash "num_key_value_heads" config))
                            (gethash "num_key_value_heads" config))
                       (and (equal family "gemma3n") 2)
                       (and (equal family "gemma3") 4) head-count)))
    (setq records (nl-llm-gguf-cli--hf-add records "general.architecture" 8 prefix)
          records (nl-llm-gguf-cli--hf-add records "general.type" 8 "model")
          records (nl-llm-gguf-cli--hf-add records "general.name" 8 (or model-name "Hugging Face Model")))
    (dolist (mapping (if (member family '("gemma" "gemma2"))
                         '(("context_length" "max_position_embeddings")
                           ("embedding_length" "hidden_size")
                           ("block_count" "num_hidden_layers")
                           ("feed_forward_length" "intermediate_size")
                           ("attention.head_count" "num_attention_heads"))
                       '(("block_count" "num_hidden_layers")
                         ("context_length" "max_position_embeddings")
                         ("embedding_length" "hidden_size")
                         ("feed_forward_length" "intermediate_size")
                         ("attention.head_count" "num_attention_heads"))))
      (let* ((value (or (gethash (cadr mapping) config)
                        (and (equal family "gemma3n")
                             (cond ((equal (cadr mapping) "max_position_embeddings") 32768)
                                   ((equal (cadr mapping) "num_hidden_layers") 35)
                                   ((equal (cadr mapping) "hidden_size") 2048)
                                   ((equal (cadr mapping) "intermediate_size") 16384)
                                   ((equal (cadr mapping) "num_attention_heads") 8)))
                        (and (equal family "gemma3")
                             (cond ((equal (cadr mapping) "max_position_embeddings") 131072)
                                   ((equal (cadr mapping) "num_attention_heads") 8)))))
             (num-blocks blocks))
        (when (and (equal family "gemma3n")
                   (equal (car mapping) "feed_forward_length")
                   (integerp num-blocks)
                   (or (numberp value)
                       (and (listp value) (= (length value) num-blocks)
                            (cl-every #'numberp value))))
          ;; Transformers' Gemma3nTextConfig expands scalar intermediate_size
          ;; to one entry per layer when AutoConfig accepts the model's layer
          ;; shapes. A rejected AutoConfig leaves b13726 with raw JSON hparams.
          (let ((pattern (gethash "activation_sparsity_pattern" config :missing))
                (layers (gethash "layer_types" config :missing)))
            (setq value
                  (cond
                   ((and (numberp value)
                         (or (memq pattern '(:missing :null))
                             (and (listp pattern) (= (length pattern) num-blocks)))
                         (or (memq layers '(:missing :null))
                             (and (listp layers) (= (length layers) num-blocks)
                                  (cl-every (lambda (layer)
                                              (member layer
                                                      '("full_attention"
                                                        "sliding_attention"
                                                        "chunked_attention"
                                                        "linear_attention")))
                                            layers))))
                    (cons 4 (make-list num-blocks value)))
                   ((listp value) (cons 4 value))
                   (t value)))))
        (when (or (numberp value) (and (consp value) (integerp (car value))))
          (setq records
                (nl-llm-gguf-cli--hf-add
                 records (concat prefix "." (car mapping))
                 (if (consp value) 9 4) value)))))
    (when (numberp kv-count)
      (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".attention.head_count_kv") 4 kv-count)))
    (when (or (eq (gethash "is_causal" config) :false)
              (eq (gethash "use_bidirectional_attention" config) t))
      (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".attention.causal") 7 nil)))
    (let* ((raw-rope (or (gethash "rope_parameters" config)
                         (gethash "rope_scaling" config)))
           (rope (if (hash-table-p raw-rope)
                     (or (gethash "full_attention" raw-rope) raw-rope)
                   raw-rope))
           (rope-type (and (hash-table-p rope)
                           (or (gethash "rope_type" rope) (gethash "type" rope))))
           (factor (and (hash-table-p rope) (gethash "factor" rope)))
           (rope-prefix (concat prefix ".rope.scaling.")))
      (cond
       ((and (equal rope-type "linear") (numberp factor))
        (setq records (nl-llm-gguf-cli--hf-add records
                                               (concat rope-prefix "type") 8 "linear")
              records (nl-llm-gguf-cli--hf-add records
                                               (concat rope-prefix "factor") 6 factor)))
       ((and (equal rope-type "yarn") (numberp factor))
        (setq records (nl-llm-gguf-cli--hf-add records
                                               (concat rope-prefix "type") 8 "yarn")
              records (nl-llm-gguf-cli--hf-add records
                                               (concat rope-prefix "factor") 6 factor))
        (let ((original (gethash "original_max_position_embeddings" rope)))
          (unless (integerp original)
            (error "gguf-hf: yarn rope scaling needs original_max_position_embeddings"))
          (setq records (nl-llm-gguf-cli--hf-add records
                                                 (concat rope-prefix "original_context_length")
                                                 4 original)))
        (let ((truncate (gethash "truncate" rope :missing))
              (ext-factor (gethash "extrapolation_factor" rope))
              (attn-factor (or (gethash "attention_factor" rope)
                               (gethash "attn_factor" rope)))
              (beta-fast (gethash "beta_fast" rope))
              (beta-slow (gethash "beta_slow" rope)))
          (unless (eq truncate :missing)
            (setq records (nl-llm-gguf-cli--hf-add records
                                                   (concat rope-prefix "yarn_truncate")
                                                   7 (if (eq truncate :false) nil truncate))))
          (dolist (field `(("yarn_ext_factor" . ,ext-factor)
                           ("yarn_attn_factor" . ,attn-factor)
                           ("yarn_beta_fast" . ,beta-fast)
                           ("yarn_beta_slow" . ,beta-slow)))
            (when (numberp (cdr field))
              (setq records (nl-llm-gguf-cli--hf-add
                             records (concat rope-prefix (car field)) 6 (cdr field)))))))
       ((member rope-type '("su" "longrope"))
        (setq records (nl-llm-gguf-cli--hf-add records
                                               (concat rope-prefix "type") 8 "longrope")))))
    (let* ((raw-rope (or (gethash "rope_parameters" config)
                         (gethash "rope_scaling" config)))
           (full-attention (and (hash-table-p raw-rope)
                                (gethash "full_attention" raw-rope)))
           (rope-theta (cond ((hash-table-p full-attention)
                              (gethash "rope_theta" full-attention))
                             ((and (member family '("gemma3" "gemma3n")) (hash-table-p raw-rope))
                              (or (gethash "rope_theta" raw-rope) 1000000.0))
                             ((member family '("gemma3" "gemma3n")) 1000000.0)
                             (t (or (gethash "global_rope_theta" config)
                                    (gethash "rope_global_theta" config)
                                    (gethash "rope_theta_global" config)
                                    (gethash "rope_theta" config)
                                    (gethash "rotary_emb_base" config))))))
      (let ((sections (if (hash-table-p raw-rope)
                          (gethash "mrope_section" raw-rope :missing)
                        :missing)))
        (unless (eq sections :missing)
          (unless (listp sections)
            (error "gguf-hf: mrope_section must be an array"))
          (setq sections (append (cl-subseq sections 0 (min 4 (length sections)))
                                 (make-list (max 0 (- 4 (length sections))) 0)))
          (setq records
                (nl-llm-gguf-cli--hf-add
                 records (concat prefix ".rope.dimension_sections") 9
                 (cons 4 (cl-subseq sections 0 4))))))
      (when (and (numberp rope-theta) (not (equal family "gemma"))
                 (member family '("llama" "mistral" "qwen2" "qwen3"
                                  "qwen2_moe" "qwen3_moe" "gemma3" "gemma3n")))
        (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".rope.freq_base")
                                               6 rope-theta)))
      (let ((sliding-rope (and (hash-table-p raw-rope)
                               (gethash "sliding_attention" raw-rope)))
            (local-rope-theta (or (gethash "local_rope_theta" config)
                                  (gethash "rope_local_theta" config)
                                  (gethash "rope_theta_local" config)
                                  (gethash "swa_rope_theta" config)
                                  (gethash "rope_local_base_freq" config)
                                  (and (member family '("gemma3" "gemma3n")) 10000.0))))
        (when (or (and (hash-table-p sliding-rope)
                       (numberp (gethash "rope_theta" sliding-rope)))
                  (numberp local-rope-theta))
          (setq records
                (nl-llm-gguf-cli--hf-add
                 records (concat prefix ".rope.freq_base_swa") 6
                 (or (and (hash-table-p sliding-rope)
                          (gethash "rope_theta" sliding-rope))
                     local-rope-theta))))))
    (let ((no-rope (gethash "no_rope_layers" config))
          (blocks (gethash "num_hidden_layers" config)))
      (when (and (listp no-rope) no-rope (integerp blocks))
        (let ((pattern (if (= (length no-rope) blocks)
                           (mapcar #'nl-llm-gguf-cli--hf-truthy no-rope)
                         (cl-loop for index below blocks
                                  collect (not (cl-some
                                                (lambda (value)
                                                  (nl-llm-gguf-cli--hf-equal index value))
                                                no-rope))))))
          (setq records
                (nl-llm-gguf-cli--hf-add
                 records (concat prefix ".attention.rope_pattern") 9
                 (cons 7 pattern))))))
    (let ((epsilon (or (gethash "rms_norm_eps" config) (gethash "norm_eps" config)
                       (and (member family '("gemma3" "gemma3n")) 1e-6))))
      (when (numberp epsilon)
        (setq records (nl-llm-gguf-cli--hf-add records
                                               (concat prefix ".attention.layer_norm_rms_epsilon") 6 epsilon))))
    (let ((epsilon (or (gethash "layer_norm_eps" config)
                       (gethash "layer_norm_epsilon" config)
                       (gethash "norm_epsilon" config))))
      (when (numberp epsilon)
        (setq records (nl-llm-gguf-cli--hf-add records
                                               (concat prefix ".attention.layer_norm_epsilon") 6 epsilon))))
    (let ((experts (or (gethash "num_local_experts" config)
                       (gethash "num_experts" config)
                       (gethash "n_routed_experts" config)))
          (used (or (gethash "num_experts_per_tok" config)
                    (gethash "num_experts_per_token" config)
                    (gethash "top_k_experts" config))))
      (when (integerp experts)
        (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".expert_count") 4 experts)))
      (when (integerp used)
        (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".expert_used_count") 4 used)))
      (let ((groups (gethash "n_group" config))
            (groups-used (gethash "topk_group" config))
            (score-func (or (gethash "score_function" config)
                            (gethash "scoring_func" config)
                            (gethash "score_func" config)
                            (gethash "moe_router_activation" config)
                            (gethash "moe_router_activation_func" config)
                            (gethash "expert_selection_fn" config)
                            (gethash "router_score_func" config)
                            (gethash "router_score_function" config))))
        (when (integerp groups)
          (setq records (nl-llm-gguf-cli--hf-add records
                                                 (concat prefix ".expert_group_count") 4 groups)))
        (when (integerp groups-used)
          (setq records (nl-llm-gguf-cli--hf-add records
                                                 (concat prefix ".expert_group_used_count") 4 groups-used)))
        (when score-func
          (let ((enum (cdr (assoc score-func '(("softmax" . 1)
                                                ("sigmoid" . 2)
                                                ("sqrtsoftplus" . 4))))))
            (unless enum (error "gguf-hf: unsupported expert score gating function %s" score-func))
            (setq records (nl-llm-gguf-cli--hf-add records
                                                   (concat prefix ".expert_gating_func") 4 enum)))))
      )
    (when (and head-dim (member family '("llama" "qwen3" "gemma" "gemma2" "gemma3" "gemma3n")))
      (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".attention.key_length") 4 head-dim)
            records (nl-llm-gguf-cli--hf-add records (concat prefix ".attention.value_length") 4 head-dim)))
    (setq records (nl-llm-gguf-cli--hf-add records "general.file_type" 4 1))
    (when (member family '("qwen2_moe" "qwen3_moe"))
      (dolist (item '(("moe_intermediate_size" . "expert_feed_forward_length")
                      ("shared_expert_intermediate_size" . "expert_shared_feed_forward_length")))
        (let ((value (gethash (car item) config)))
          (when (numberp value)
            (setq records
                  (nl-llm-gguf-cli--hf-add records
                                           (concat prefix "." (cdr item)) 4 value))))))
    (when (member family '("qwen2" "qwen3"))
      (let ((pooling (nl-llm-gguf-cli--hf-pooling-type directory))
            (classifier-pooling (gethash "classifier_pooling" config :missing))
            (classifier-activation (gethash "classifier_activation" config :missing)))
        (when pooling
          (setq records
                (nl-llm-gguf-cli--hf-add records (concat prefix ".pooling_type") 4 pooling)))
        (when (not (memq classifier-pooling '(:missing :null)))
          (let ((enum (cdr (assoc classifier-pooling '(("mean" . 1) ("cls" . 2))))))
            (unless enum (error "gguf-hf: unsupported classifier_pooling: %s" classifier-pooling))
            (setq records
                  (nl-llm-gguf-cli--hf-add records
                                           (concat prefix ".classifier.pooling_type") 4 enum))))
        (when (not (memq classifier-activation '(:missing :null)))
          (unless (member classifier-activation '("gelu" "silu" "tanh"))
            (error "gguf-hf: unsupported classifier_activation: %s" classifier-activation))
          (setq records
                (nl-llm-gguf-cli--hf-add records
                                         (concat prefix ".classifier.activation") 8
                                         classifier-activation)))))
    (when (equal family "gemma")
      (setq records (nl-llm-gguf-cli--hf-add records "gemma.rope.freq_base" 6
                                             (or (gethash "rope_theta" config) 10000.0))))
    (when (equal family "gemma2")
      (setq records (nl-llm-gguf-cli--hf-add records "gemma2.rope.freq_base" 6
                                             (or (gethash "rope_theta" config) 10000.0))))
    (when (and (member family '("gemma3" "gemma3n"))
               (hash-table-p (gethash "rope_parameters" config))
               (hash-table-p (gethash "full_attention" (gethash "rope_parameters" config)))
               (not (numberp (gethash "rope_theta"
                                      (gethash "full_attention"
                                               (gethash "rope_parameters" config))))))
      (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".rope.freq_base") 6 1000000.0)))
    (when (equal family "gemma2")
      (dolist (item '(("attn_logit_softcapping" . "gemma2.attn_logit_softcapping")
                      ("final_logit_softcapping" . "gemma2.final_logit_softcapping")
                      ("sliding_window" . "gemma2.attention.sliding_window")))
        (let ((value (gethash (car item) config)))
          (when (numberp value)
            (setq records (nl-llm-gguf-cli--hf-add
                           records (cdr item)
                           (if (equal (car item) "sliding_window") 4 6) value))))))
    (when (member family '("gemma3" "gemma3n"))
      (let ((softcap (or (gethash "final_logit_softcapping" config)
                         (and (equal family "gemma3n") 30.0)))
            (window (or (gethash "sliding_window" config)
                        (and (equal family "gemma3n") 512))))
        (when (and (numberp softcap) (/= softcap 0))
          (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".final_logit_softcapping") 6 softcap)))
        (when (and (numberp window)
                   (not (equal (gethash "sliding_window_pattern" config :missing) 1)))
          (setq records (nl-llm-gguf-cli--hf-add records (concat prefix ".attention.sliding_window") 4 window)))) )
    (when (equal family "gemma3n")
      (let ((active (gethash "altup_active_idx" config :missing))
            (inputs (gethash "altup_num_inputs" config :missing))
            (per-layer (gethash "hidden_size_per_layer_input" config :missing))
            (shared (gethash "num_kv_shared_layers" config :missing))
            (sparsity (gethash "activation_sparsity_pattern" config :missing))
            (layers (gethash "layer_types" config :missing)))
        (when (eq active :missing) (setq active 0))
        (when (eq inputs :missing) (setq inputs 4))
        (when (eq per-layer :missing) (setq per-layer 256))
        (when (eq shared :missing) (setq shared 15))
        (when (memq sparsity '(:missing :null))
          (let ((sparse-count (if (> blocks 10) 10 0)))
            (setq sparsity
                  (append (make-list sparse-count 0.95)
                          (make-list (- blocks sparse-count) 0.0)))))
        (when (memq layers '(:missing :null))
          (setq layers
                (cl-loop for index below blocks
                         collect (if (zerop (% (1+ index) 5))
                                     "full_attention" "sliding_attention"))))
        (unless (and (integerp active) (integerp inputs) (integerp per-layer)
                     (integerp shared) (listp sparsity) (listp layers)
                     (cl-every #'numberp sparsity) (cl-every #'stringp layers))
          (error "gguf-hf: invalid Gemma3n metadata parameter type"))
        (unless (= inputs 4)
          (error "gguf-hf: b13726 Gemma3n conversion requires altup_num_inputs=4"))
        (setq records
              (nl-llm-gguf-cli--hf-add records (concat prefix ".altup.active_idx") 4 active)
              records
              (nl-llm-gguf-cli--hf-add records (concat prefix ".altup.num_inputs") 4 inputs)
              records
              (nl-llm-gguf-cli--hf-add records
                                       (concat prefix ".embedding_length_per_layer_input")
                                       4 per-layer)
              records
              (nl-llm-gguf-cli--hf-add records
                                       (concat prefix ".attention.shared_kv_layers") 4 shared)
              records
              (nl-llm-gguf-cli--hf-add
               records (concat prefix ".activation_sparsity_scale") 9
               (cons 6
                     (mapcar #'nl-llm-gguf-cli--hf-normal-icdf-f32 sparsity)))
              records
              (nl-llm-gguf-cli--hf-add
               records (concat prefix ".attention.sliding_window_pattern") 9
               (cons 7
                     (mapcar (lambda (layer) (equal layer "sliding_attention")) layers))))))
    (when (member family '("llama" "mistral"))
      (setq records (nl-llm-gguf-cli--hf-add records "llama.vocab_size" 4
                                             (or (gethash "vocab_size" config) (length tokens)))
            records (nl-llm-gguf-cli--hf-add records "llama.rope.dimension_count" 4 head-dim)))
    (setq records (nl-llm-gguf-cli--hf-add records "general.quantization_version" 4 2))
    (when (member family '("llama" "mistral"))
      (let ((value (gethash "add_prefix_space" tokenizer-config :missing)))
        (unless (memq value '(:missing :null))
          (setq records
                (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.add_space_prefix" 7
                                         (nl-llm-gguf-cli--hf-truthy value))))))
    (setq records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.model" 8 "llama")
          records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.pre" 8 "default")
          records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.tokens" 9 (cons 8 tokens))
          records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.scores" 9 (cons 6 scores))
          records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.token_type" 9 (cons 5 token-types)))
    (when (member family '("llama" "mistral" "gemma2" "gemma3" "gemma3n"))
      (let* ((bos (nl-llm-gguf-cli--hf-token-content (or (gethash "bos_token" tokenizer-config)
                                                         (gethash "bos_token" special-map))))
             (eos (nl-llm-gguf-cli--hf-token-content (or (gethash "eos_token" tokenizer-config)
                                                         (gethash "eos_token" special-map))))
             (bos-id (or (gethash "bos_token_id" config)
                         (and bos (cl-position bos tokens :test #'equal))))
             (eos-id (or (gethash "eos_token_id" config)
                         (and eos (cl-position eos tokens :test #'equal)))))
        (when bos-id (setq records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.bos_token_id" 4 bos-id)))
        (when eos-id (setq records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.eos_token_id" 4 eos-id)))
        (dolist (item '(("unk" . "unknown_token_id")
                        ("sep" . "seperator_token_id")
                        ("pad" . "padding_token_id")
                        ("mask" . "mask_token_id")))
          (let* ((name (car item))
                 (field (concat name "_token"))
                 (token (nl-llm-gguf-cli--hf-token-content
                         (or (gethash field tokenizer-config)
                             (gethash field special-map))))
                 (id (or (gethash (concat name "_token_id") config)
                         (and token (cl-position token tokens :test #'equal)))))
            (when id
              (setq records
                    (nl-llm-gguf-cli--hf-add
                     records (concat "tokenizer.ggml." (cdr item)) 4 id)))))))
    (dolist (item '(("add_bos_token" . "tokenizer.ggml.add_bos_token")
                    ("add_eos_token" . "tokenizer.ggml.add_eos_token")
                    ("add_sep_token" . "tokenizer.ggml.add_sep_token")))
      (let ((value (gethash (car item) tokenizer-config :missing)))
        (when (or (eq value t) (eq value :false))
          (unless (eq value :missing)
            (setq records (nl-llm-gguf-cli--hf-add records (cdr item) 7
                                                   (if (eq value :false) nil value)))))))
    (when (equal family "gemma")
      (dolist (item '(("tokenizer.ggml.bos_token_id" 2) ("tokenizer.ggml.eos_token_id" 1)
                      ("tokenizer.ggml.padding_token_id" 0) ("tokenizer.ggml.eot_token_id" 107)))
        (setq records (nl-llm-gguf-cli--hf-add records (car item) 4 (cadr item))))
      (setq records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.add_space_prefix" 7 nil)))
    (when (equal family "gemma2")
      (setq records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.add_space_prefix" 7 nil)))
    (when (member family '("gemma3" "gemma3n"))
      (setq records (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.add_space_prefix" 7 nil)))
    (let ((value (gethash "clean_up_tokenization_spaces" tokenizer-config :missing)))
      (when (or (eq value t) (eq value :false))
        (unless (eq value :missing)
          (setq records
                (nl-llm-gguf-cli--hf-add records "tokenizer.ggml.clean_spaces" 7
                                         (if (eq value :false) nil value))))))
    (let* ((jinja (expand-file-name "chat_template.jinja" directory))
           (chat-json (expand-file-name "chat_template.json" directory))
           (template (gethash "chat_template" tokenizer-config)))
      (cond ((file-exists-p jinja)
             (setq template (with-temp-buffer
                              (insert-file-contents jinja)
                              (buffer-string)))
             (let ((additional (expand-file-name "additional_chat_templates" directory)))
               (when (file-directory-p additional)
                 (let ((files (directory-files additional t "\\.jinja\\'")))
                   (when files
                     (setq template
                           (cons (list (cons "name" "default") (cons "template" template))
                                 (mapcar
                                  (lambda (file)
                                    (list (cons "name" (file-name-base file))
                                          (cons "template"
                                                (with-temp-buffer
                                                  (insert-file-contents file)
                                                  (buffer-string)))))
                                  files))))))))
            ((file-exists-p chat-json)
             (setq template
                   (gethash "chat_template"
                            (nl-llm-gguf-cli--hf-json chat-json)))))
      (when (or (stringp template) (listp template))
       (dolist (replacement (nl-llm-gguf-cli--set-chat-template nil template))
        (let ((value (cdr replacement)))
          (setq records
                (nl-llm-gguf-cli--hf-add
                 records (car replacement)
                 (if (and (consp value) (eq (car value) :array)) 9 8)
                 (if (and (consp value) (eq (car value) :array))
                     (cons (nth 1 value) (cddr value))
                   value)))))))
    (nl-llm-gguf-write-new output records nil 3 32 'no-pad)))

(defun nl-llm-gguf-cli--float32-bits-to-f16 (bits)
  "Convert IEEE binary32 BITS to a round-to-nearest-even binary16 integer."
  (let* ((sign (ash (logand bits #x80000000) -16))
         (exponent (logand (ash bits -23) 255))
         (fraction (logand bits #x7fffff)))
    (cond
     ((= exponent 255)
      (if (= fraction 0) (logior sign #x7c00)
        (logior sign #x7c00 (max 1 (ash fraction -13)))))
     ((= exponent 0) sign)
     ((< exponent 113)
      (let ((subnormal (nl-llm-gguf-write--round-shift
                        (+ fraction #x800000) (- 126 exponent))))
        (if (>= subnormal 1024) (logior sign #x0400)
          (logior sign subnormal))))
     (t
      (let* ((half-exponent (- exponent 112))
             (half-fraction (nl-llm-gguf-write--round-shift fraction 13)))
        (when (>= half-fraction 1024)
          (setq half-exponent (1+ half-exponent) half-fraction 0))
        (if (>= half-exponent 31) (logior sign #x7c00)
          (logior sign (ash half-exponent 10) half-fraction)))))))

(defun nl-llm-gguf-cli--float16-bits-to-f32 (bits)
  "Convert IEEE binary16 BITS to its exactly equivalent binary32 integer."
  (let ((sign (ash (logand bits #x8000) 16))
        (exponent (logand (ash bits -10) 31))
        (fraction (logand bits #x3ff)))
    (cond
     ((= exponent 31)
      (logior sign #x7f800000 (ash fraction 13)))
     ((= exponent 0)
      (if (= fraction 0) sign
        (let ((binary-exponent -14))
          (while (< fraction 1024)
            (setq fraction (ash fraction 1)
                  binary-exponent (1- binary-exponent)))
          (setq fraction (logand fraction #x3ff))
          (logior sign (ash (+ binary-exponent 127) 23) (ash fraction 13)))))
     (t (logior sign (ash (+ exponent 112) 23) (ash fraction 13))))))

(defun nl-llm-gguf-cli--float32-bits-to-bf16 (bits)
  "Convert IEEE binary32 BITS to bfloat16 with ties-to-even rounding."
  (let* ((upper (ash bits -16)) (lower (logand bits #xffff))
         (exponent (logand (ash bits -23) 255))
         (fraction (logand bits #x7fffff)))
    (if (= exponent 255)
        (if (= fraction 0) upper
          (logior upper (max 1 (logand (ash fraction -16) #x7f))))
      (+ upper (if (or (> lower #x8000)
                       (and (= lower #x8000) (= (logand upper 1) 1))) 1 0)))))

(defun nl-llm-gguf-cli--float64-to-f16 (value)
  "Convert binary64 VALUE directly to IEEE binary16, with ties to even."
  (let* ((bits (nl-llm-gguf-write--float-bits value 64))
         (sign (ash (logand bits #x8000000000000000) -48))
         (exponent (logand (ash bits -52) 2047))
         (fraction (logand bits #xfffffffffffff)))
    (cond
     ((= exponent 2047)
      (if (= fraction 0) (logior sign #x7c00)
        (logior sign #x7c00 (max 1 (ash fraction -42)))))
     ((= exponent 0) sign)
     ((< exponent 1009)
      (let ((subnormal (nl-llm-gguf-write--round-shift
                        (+ fraction #x10000000000000) (- 1051 exponent))))
        (if (>= subnormal 1024) (logior sign #x0400)
          (logior sign subnormal))))
     (t
      (let* ((half-exponent (- exponent 1008))
             (half-fraction (nl-llm-gguf-write--round-shift fraction 42)))
        (when (>= half-fraction 1024)
          (setq half-exponent (1+ half-exponent) half-fraction 0))
        (if (>= half-exponent 31) (logior sign #x7c00)
          (logior sign (ash half-exponent 10) half-fraction)))))))

(defun nl-llm-gguf-cli--float64-to-bf16 (value)
  "Convert binary64 VALUE directly to bfloat16, with ties to even."
  (let* ((bits (nl-llm-gguf-write--float-bits value 64))
         (sign (ash (logand bits #x8000000000000000) -48))
         (exponent (logand (ash bits -52) 2047))
         (fraction (logand bits #xfffffffffffff)))
    (cond
     ((= exponent 2047)
      (if (= fraction 0) (logior sign #x7f80)
        (logior sign #x7f80 (max 1 (ash fraction -45)))))
     ((= exponent 0) sign)
     ((< exponent 897)
      (let ((subnormal (nl-llm-gguf-write--round-shift
                        (+ fraction #x10000000000000) (- 942 exponent))))
        (if (>= subnormal 128) (logior sign #x0080)
          (logior sign subnormal))))
     (t
      (let* ((bf-exponent (- exponent 896))
             (bf-fraction (nl-llm-gguf-write--round-shift fraction 45)))
        (when (>= bf-fraction 128)
          (setq bf-exponent (1+ bf-exponent) bf-fraction 0))
        (if (>= bf-exponent 255) (logior sign #x7f80)
          (logior sign (ash bf-exponent 7) bf-fraction)))))))

(defun nl-llm-gguf-cli--float8-bits-to-f32 (bits exponent-bits fraction-bits bias finite-only)
  "Decode 8-bit float BITS to binary32 value.
EXPONENT-BITS and FRACTION-BITS select the encoding; FINITE-ONLY marks
the e4m3fn encoding used by safetensors F8_E4M3."
  (let* ((sign (if (/= 0 (logand bits #x80)) -1.0 1.0))
         (fraction-mask (1- (ash 1 fraction-bits)))
         (fraction (logand bits fraction-mask))
         (exponent-mask (1- (ash 1 exponent-bits)))
         (exponent (logand (ash bits (- fraction-bits)) exponent-mask)))
    (cond
     ((and (eq finite-only 'fnuz) (= bits #x80)) 0.0e+NaN)
     ((= exponent 0) (* sign fraction (expt 2 (- 1 bias fraction-bits))))
     ((eq finite-only 'fnuz)
      (* sign (+ 1.0 (/ fraction (float (ash 1 fraction-bits))))
         (expt 2 (- exponent bias))))
     ((and (= exponent exponent-mask) (not finite-only))
      (if (= fraction 0) (* sign 1.0e+INF) 0.0e+NaN))
     ((and finite-only (= exponent exponent-mask) (= fraction fraction-mask)) 0.0e+NaN)
     (t (* sign (+ 1.0 (/ fraction (float (ash 1 fraction-bits))))
           (expt 2 (- exponent bias)))))))

(defun nl-llm-gguf-cli--float8-bits-to-f32-bits (bits exponent-bits fraction-bits bias finite-only)
  "Decode Float8 BITS to exact IEEE binary32 bits, retaining NaN payloads."
  (let* ((fraction-mask (1- (ash 1 fraction-bits)))
         (fraction (logand bits fraction-mask))
         (exponent-mask (1- (ash 1 exponent-bits)))
         (exponent (logand (ash bits (- fraction-bits)) exponent-mask))
         (sign (if (/= 0 (logand bits #x80)) #x80000000 0)))
    (if (and (eq finite-only 'fnuz) (= bits #x80))
        #x7f800001
      (if (and (not (eq finite-only 'fnuz)) (= exponent exponent-mask)
             (if finite-only (= fraction fraction-mask) (/= fraction 0)))
          (logior sign #x7f800000 #x400000
                  (ash fraction (- 23 fraction-bits)))
        (nl-llm-gguf-write--float-bits
         (nl-llm-gguf-cli--float8-bits-to-f32
          bits exponent-bits fraction-bits bias finite-only) 32)))))

(defun nl-llm-gguf-cli--convert-lora-float-data (data source-type output-type)
  "Convert raw DATA from SOURCE-TYPE to OUTPUT-TYPE without float tolerance."
  (if (eq source-type output-type) data
    (let ((source-bytes (cond ((memq source-type '(f8_e4m3 f8_e5m2
                                                    f8_e4m3fnuz f8_e5m2fnuz)) 1)
                              ((eq source-type 'f32) 4)
                              ((eq source-type 'f64) 8) (t 2)))
          (output-bytes (if (eq output-type 'f32) 4 2))
          (offset 0) (pieces nil))
      (while (< offset (length data))
        (let* ((source-value (and (eq source-type 'f64)
                                  (car (nl-llm-gguf--scalar-bytes data offset 12))))
               (source-bits (if (= source-bytes 4)
                                (logior (aref data offset)
                                        (ash (aref data (+ offset 1)) 8)
                                        (ash (aref data (+ offset 2)) 16)
                                        (ash (aref data (+ offset 3)) 24))
                              (if (= source-bytes 8) 0
                                (if (= source-bytes 1) (aref data offset)
                                  (logior (aref data offset) (ash (aref data (+ offset 1)) 8))))))
               (float-bits (cond ((eq source-type 'f64)
                                  (nl-llm-gguf-write--float-bits source-value 32))
                                 ((eq source-type 'f32) source-bits)
                                 ((eq source-type 'f16)
                                  (nl-llm-gguf-cli--float16-bits-to-f32 source-bits))
                                 ((eq source-type 'f8_e4m3)
                                  (nl-llm-gguf-cli--float8-bits-to-f32-bits
                                   source-bits 4 3 7 t))
                                 ((eq source-type 'f8_e5m2)
                                  (nl-llm-gguf-cli--float8-bits-to-f32-bits
                                   source-bits 5 2 15 nil))
                                 ((eq source-type 'f8_e4m3fnuz)
                                  (nl-llm-gguf-cli--float8-bits-to-f32-bits
                                   source-bits 4 3 8 'fnuz))
                                 ((eq source-type 'f8_e5m2fnuz)
                                  (nl-llm-gguf-cli--float8-bits-to-f32-bits
                                   source-bits 5 2 16 'fnuz))
                                 ((eq source-type 'bf16) (ash source-bits 16))))
               (converted (cond ((and (eq source-type 'f64) (eq output-type 'f16))
                                 (nl-llm-gguf-cli--float64-to-f16 source-value))
                                ((and (eq source-type 'f64) (eq output-type 'bf16))
                                 (nl-llm-gguf-cli--float64-to-bf16 source-value))
                                ((and (memq source-type '(f8_e4m3fnuz f8_e5m2fnuz))
                                      (= source-bits #x80) (eq output-type 'bf16))
                                 #x7fc0)
                                ((eq output-type 'f32) float-bits)
                                ((eq output-type 'f16)
                                 (nl-llm-gguf-cli--float32-bits-to-f16 float-bits))
                                ((eq output-type 'bf16)
                                 (nl-llm-gguf-cli--float32-bits-to-bf16 float-bits)))))
          (push (nl-llm-gguf-write--uint converted output-bytes) pieces))
        (setq offset (+ offset source-bytes)))
      (apply #'concat (nreverse pieces)))))

(defun nl-llm-gguf-cli--f32-round (number)
  "Round NUMBER to IEEE binary32 and return its exact Elisp value."
  (let ((bytes (nl-llm-gguf-write--uint
                (nl-llm-gguf-write--float-bits number 32) 4)))
    (car (nl-llm-gguf--scalar-bytes bytes 0 6))))

(defun nl-llm-gguf-cli--quantize-q8-0 (data rows columns)
  "Quantize row-major F32 DATA to b13726 Q8_0 for ROWS by COLUMNS."
  (unless (= (% columns 32) 0) (error "gguf-lora: Q8_0 columns must be divisible by 32"))
  (let ((blocks nil))
    (dotimes (row rows)
      (dotimes (block (/ columns 32))
        (let ((values nil) (maximum 0.0))
          (dotimes (index 32)
            (let* ((offset (* (+ (* row columns) (* block 32) index) 4))
                   (value (car (nl-llm-gguf--scalar-bytes data offset 6))))
              (push value values)
              (setq maximum (max maximum (abs value)))))
          (setq values (nreverse values))
          (let* ((scale (if (= maximum 0.0) 0.0
                          (nl-llm-gguf-cli--f32-round (/ maximum 127.0))))
                 (inverse (if (= scale 0.0) 0.0
                            (nl-llm-gguf-cli--f32-round (/ 1.0 scale))))
                 (scale-bits (nl-llm-gguf-write--float-bits scale 32))
                 (packed (list (nl-llm-gguf-write--uint
                                (nl-llm-gguf-cli--float32-bits-to-f16 scale-bits) 2))))
            (dolist (value values)
              (let* ((product (nl-llm-gguf-cli--f32-round (* value inverse)))
                     (absolute (abs product))
                     (rounded (+ (floor absolute)
                                 (if (>= (- absolute (floor absolute)) 0.5) 1 0)))
                     (quantized (* (if (< product 0) -1 1) (min rounded 127))))
                (push (nl-llm-gguf-write--uint quantized 1) packed)))
            (push (apply #'concat (nreverse packed)) blocks)))))
    (apply #'concat (nreverse blocks))))

(defun nl-llm-gguf-cli--transpose-float-data (data rows columns element-bytes)
  "Transpose row-major DATA with ROWS by COLUMNS and ELEMENT-BYTES bytes each."
  (let (pieces)
    (dotimes (column columns)
      (dotimes (row rows)
        (let ((offset (* (+ (* row columns) column) element-bytes)))
          (push (substring data offset (+ offset element-bytes)) pieces))))
    (apply #'concat (nreverse pieces))))

(defun nl-llm-gguf-cli--lora-bin-u32 (bytes position)
  "Read a little-endian 32-bit integer from BYTES at POSITION."
  (logior (aref bytes position) (ash (aref bytes (+ position 1)) 8)
          (ash (aref bytes (+ position 2)) 16) (ash (aref bytes (+ position 3)) 24)))

(defun nl-llm-gguf-cli--lora-bin-int (bytes position)
  "Read a PyTorch pickle integer from BYTES at POSITION."
  (pcase (aref bytes position)
    (75 (cons (aref bytes (1+ position)) (+ position 2)))
    (77 (cons (logior (aref bytes (1+ position)) (ash (aref bytes (+ position 2)) 8))
              (+ position 3)))
    (74 (cons (nl-llm-gguf-cli--lora-bin-u32 bytes (1+ position)) (+ position 5)))
    (_ (error "gguf-lora: unsupported PyTorch pickle integer opcode"))))

(defun nl-llm-gguf-cli--lora-bin-dtype (class)
  "Map PyTorch STORAGE CLASS to a GGUF converter source dtype."
  (cond ((string-suffix-p "FloatStorage" class) "F32")
        ((string-suffix-p "HalfStorage" class) "F16")
        ((string-suffix-p "BFloat16Storage" class) "BF16")
        ((string-suffix-p "DoubleStorage" class) "F64")
        ((equal class "float8_e4m3fn") "F8_E4M3")
        ((equal class "float8_e5m2") "F8_E5M2")
        ((equal class "float8_e4m3fnuz") "F8_E4M3FNUZ")
        ((equal class "float8_e5m2fnuz") "F8_E5M2FNUZ")
        (t (error "gguf-lora: unsupported PyTorch storage class %s" class))))

(defun nl-llm-gguf-cli--lora-bin-pickle-end (bytes start)
  "Return the byte after a protocol-2 pickle in BYTES at START."
  (let ((position start) (size (length bytes)) done)
    (while (and (< position size) (not done))
      (let ((opcode (aref bytes position)))
        (setq position (1+ position))
        (pcase opcode
          (46 (setq done t))
          (128 (setq position (1+ position)))
          (138 (let ((n (aref bytes position))) (setq position (+ position 1 n))))
          ((or 74 114) (setq position (+ position 4)))
          (77 (setq position (+ position 2)))
          ((or 75 113 104) (setq position (1+ position)))
          (88 (setq position (+ position 4
                                (nl-llm-gguf-cli--lora-bin-u32 bytes position))))
          (140 (let ((n (aref bytes position))) (setq position (+ position 1 n))))
          (143 (setq position (+ position 8)))
          (99 (let ((line1 (string-search (string 10) bytes position)))
                (unless line1 (error "gguf-lora: malformed legacy pickle global"))
                (let ((line2 (string-search (string 10) bytes (1+ line1))))
                  (unless line2 (error "gguf-lora: malformed legacy pickle global"))
                  (setq position (1+ line2)))))
          ((or 40 41 82 81 78 116 117 101 93 125 136 137 134) nil)
          (_ (error "gguf-lora: unsupported legacy pickle opcode %d" opcode)))))
    (unless done (error "gguf-lora: truncated legacy PyTorch pickle"))
    position))

(defun nl-llm-gguf-cli--lora-bin-legacy-entries (path)
  "Return entries from a protocol-2 legacy PyTorch archive PATH."
  (let* ((bytes (nl-llm-gguf--read path 0 (file-attribute-size (file-attributes path))))
         (ends (list 0)) (position 0) (entries (make-hash-table :test 'equal))
         main storage-keys descriptors)
    (dotimes (_ 5)
      (setq position (nl-llm-gguf-cli--lora-bin-pickle-end bytes position))
      (push position ends))
    (setq ends (nreverse ends)
          main (substring bytes (nth 3 ends) (nth 4 ends)))
    (let ((scan (nth 4 ends)) (end (nth 5 ends)))
      (while (< scan end)
        (if (= (aref bytes scan) 88)
            (let* ((length (nl-llm-gguf-cli--lora-bin-u32 bytes (1+ scan)))
                   (finish (+ scan 5 length)))
              (when (> finish end) (error "gguf-lora: malformed legacy storage list"))
              (push (decode-coding-string (substring bytes (+ scan 5) finish) 'utf-8 t)
                    storage-keys)
              (setq scan finish))
          (setq scan (1+ scan))))
      (setq storage-keys (nreverse storage-keys)))
    (let ((scan 0) storage-class storage-id storage-count after-cpu)
      (while (< scan (length main))
        (let ((opcode (aref main scan)))
          (pcase opcode
            (99
             (let* ((line1 (string-search (string 10) main (1+ scan)))
                    (line2 (and line1 (string-search (string 10) main (1+ line1)))))
               (when line2
                 (let ((global (concat (substring main (1+ scan) line1) " "
                                       (substring main (1+ line1) line2))))
                   (when (string-match "\\`torch \\(.*\\)Storage\\'" global)
                     (setq storage-class (concat (match-string 1 global) "Storage")))
                   (when (member global '("torch float8_e4m3fn" "torch float8_e5m2"
                                          "torch float8_e4m3fnuz" "torch float8_e5m2fnuz"))
                     (setq storage-class (substring global 6))))
                 (setq scan (1+ line2)))))
            (88
             (let* ((length (nl-llm-gguf-cli--lora-bin-u32 main (1+ scan)))
                    (finish (+ scan 5 length))
                    (value (decode-coding-string
                            (substring main (+ scan 5) finish) 'utf-8 t)))
               (when (string-match-p "\\`[0-9]+\\'" value) (setq storage-id value))
               (when (equal value "cpu") (setq after-cpu t))
               (setq scan finish)))
            ((or 75 77 74)
             (let ((integer (nl-llm-gguf-cli--lora-bin-int main scan)))
               (when (and storage-id after-cpu (null storage-count))
                 (setq storage-count (car integer)))
               (setq scan (cdr integer))))
            (81
             (when (and storage-id storage-class storage-count)
               (push (cons storage-id (cons storage-class storage-count)) descriptors))
             (setq storage-id nil storage-count nil after-cpu nil
                   scan (1+ scan)))
            (104
             (when storage-id (setq after-cpu t))
             (setq scan (+ scan 2)))
            ((or 128 113 138 114 140 143 40 41 82 78 116 117 101 93 125 136 137 134)
             (setq scan (1+ scan)))
            (_ (setq scan (1+ scan)))))))
    (setq descriptors (nreverse descriptors))
    (let ((data-position (nth 5 ends)))
      (dolist (key storage-keys)
        (let* ((descriptor (cdr (assoc key descriptors)))
               (dtype (and descriptor
                           (nl-llm-gguf-cli--lora-bin-dtype (car descriptor))))
               (_ (when (member dtype '("F8_E4M3" "F8_E5M2"
                                        "F8_E4M3FNUZ" "F8_E5M2FNUZ"))
                    (error "gguf-lora: legacy PyTorch Float8 storage is unsupported")))
               (bytes-per-element (and dtype
                                       (cond ((member dtype '("F16" "BF16")) 2)
                                             ((equal dtype "F64") 8)
                                             ((member dtype '("F8_E4M3" "F8_E5M2"
                                                              "F8_E4M3FNUZ" "F8_E5M2FNUZ")) 1)
                                             (t 4))))
               (length (and descriptor (* (cdr descriptor) bytes-per-element)))
               (stored-count (and (<= (+ data-position 8) (length bytes))
                                  (nl-llm-gguf-cli--lora-bin-u32 bytes data-position))))
          (unless (and descriptor length (= stored-count (cdr descriptor))
                       (<= (+ data-position 8 length) (length bytes)))
            (error "gguf-lora: malformed legacy PyTorch storage %s" key))
          (puthash (concat "data/" key)
                   (substring bytes (+ data-position 8) (+ data-position 8 length)) entries)
          (setq data-position (+ data-position 8 length)))))
    (puthash "data.pkl" main entries)
    entries))

(defun nl-llm-gguf-cli--lora-bin-zip (path)
  "Return entries from stored ZIP archive PATH as an equal hash table."
  (let* ((size (file-attribute-size (file-attributes path)))
         (bytes (nl-llm-gguf--read path 0 size))
         (entries (make-hash-table :test 'equal))
         (position (- size 22)) (directory-offset nil) (entry-count nil))
    (while (and (>= position (max 0 (- size 65557))) (null directory-offset))
      (if (and (<= (+ position 22) size)
               (= (nl-llm-gguf-cli--lora-bin-u32 bytes position) #x06054b50))
          (setq directory-offset (nl-llm-gguf-cli--lora-bin-u32 bytes (+ position 16))
                entry-count (logior (aref bytes (+ position 10))
                                    (ash (aref bytes (+ position 11)) 8)))
        (setq position (1- position))))
    (unless directory-offset (error "gguf-lora: PyTorch archive has no ZIP directory"))
    (setq position directory-offset)
    (dotimes (_ entry-count)
      (unless (and (<= (+ position 46) size)
                   (= (nl-llm-gguf-cli--lora-bin-u32 bytes position) #x02014b50))
        (error "gguf-lora: malformed PyTorch ZIP directory"))
      (let* ((method (logior (aref bytes (+ position 10)) (ash (aref bytes (+ position 11)) 8)))
             (compressed (nl-llm-gguf-cli--lora-bin-u32 bytes (+ position 20)))
             (crc32 (nl-llm-gguf-cli--lora-bin-u32 bytes (+ position 16)))
             (uncompressed (nl-llm-gguf-cli--lora-bin-u32 bytes (+ position 24)))
             (name-length (logior (aref bytes (+ position 28)) (ash (aref bytes (+ position 29)) 8)))
             (extra-length (logior (aref bytes (+ position 30)) (ash (aref bytes (+ position 31)) 8)))
             (comment-length (logior (aref bytes (+ position 32)) (ash (aref bytes (+ position 33)) 8)))
             (local-offset (nl-llm-gguf-cli--lora-bin-u32 bytes (+ position 42)))
             (name-start (+ position 46))
             (name (decode-coding-string (substring bytes name-start (+ name-start name-length)) 'utf-8 t))
             (local-name-length (logior (aref bytes (+ local-offset 26))
                                        (ash (aref bytes (+ local-offset 27)) 8)))
             (local-extra-length (logior (aref bytes (+ local-offset 28))
                                         (ash (aref bytes (+ local-offset 29)) 8)))
             (data-start (+ local-offset 30 local-name-length local-extra-length))
             (data-end (+ data-start compressed))
             (payload (substring bytes data-start data-end)))
        (when (> data-end size) (error "gguf-lora: truncated PyTorch ZIP entry"))
        (unless (memq method '(0 8))
          (error "gguf-lora: unsupported PyTorch ZIP compression method %d" method))
        (when (= method 8)
          (with-temp-buffer
            (set-buffer-multibyte nil)
            (insert (unibyte-string 31 139 8 0 0 0 0 0 0 255))
            (insert payload)
            (insert (nl-llm-gguf-write--uint crc32 4)
                    (nl-llm-gguf-write--uint uncompressed 4))
            (unless (zlib-decompress-region (point-min) (point-max))
              (error "gguf-lora: invalid compressed PyTorch ZIP entry"))
            (setq payload (buffer-string))))
        (unless (= (length payload) uncompressed)
          (error "gguf-lora: PyTorch ZIP entry size mismatch"))
        (puthash name payload entries)
        (setq position (+ name-start name-length extra-length comment-length))))
    entries))

(defun nl-llm-gguf-cli--lora-bin-open (path)
  "Read stored/deflated ZIP and protocol-2 legacy PyTorch adapter archives."
  (let* ((size (file-attribute-size (file-attributes path)))
         (zip-p (and (>= size 2)
                     (equal (nl-llm-gguf--read path 0 2) "PK")))
         (entries (if zip-p
                      (nl-llm-gguf-cli--lora-bin-zip path)
                    (nl-llm-gguf-cli--lora-bin-legacy-entries path)))
         (pickle nil) (prefix nil) (position 0)
         (tensors (make-hash-table :test 'equal)) (tensor-order nil) storage-class)
    (maphash (lambda (name data)
               (when (string-suffix-p "data.pkl" name)
                 (setq pickle data
                       prefix (substring name 0 (- (length name) 8)))))
             entries)
    (unless pickle (error "gguf-lora: PyTorch archive has no data.pkl"))
    (while (< position (length pickle))
      (if (or (/= (aref pickle position) 88) (> (+ position 5) (length pickle)))
          (setq position (1+ position))
        (let* ((name-length (nl-llm-gguf-cli--lora-bin-u32 pickle (1+ position)))
               (name-end (+ position 5 name-length)))
          (if (> name-end (length pickle))
              (setq position (1+ position))
            (let* ((name (decode-coding-string (substring pickle (+ position 5) name-end) 'utf-8 t))
                   (next-position name-end))
              (when (or (string-match-p "\\.lora_\\(?:A\\|B\\)\\.weight\\'" name)
                        (string-match-p "\\.lora_embedding_[AB]\\'" name))
                (let ((persistent (string-search (string 81) pickle name-end))
                      (scan name-end) storage-id shape offset)
                  (unless persistent (error "gguf-lora: malformed PyTorch tensor pickle"))
                  (while (< scan persistent)
                    (cond
                     ((= (aref pickle scan) 99)
                      (let* ((line1 (string-search (string 10) pickle (1+ scan)))
                             (line2 (and line1 (string-search (string 10) pickle (1+ line1)))))
                        (when line2
                          (let ((global (concat
                                         (decode-coding-string
                                          (substring pickle (1+ scan) line1) 'utf-8 t)
                                         " "
                                         (decode-coding-string
                                          (substring pickle (1+ line1) line2) 'utf-8 t))))
                            (when (string-match "\\`torch \\(.*\\)Storage\\'" global)
                              (setq storage-class (concat (match-string 1 global) "Storage")))
                            (when (member global '("torch float8_e4m3fn" "torch float8_e5m2"
                                                   "torch float8_e4m3fnuz" "torch float8_e5m2fnuz"))
                              (setq storage-class (substring global 6))))
                          (setq scan (1+ line2)))))
                     ((= (aref pickle scan) 88)
                      (if (> (+ scan 5) (length pickle))
                          (setq scan (1+ scan))
                        (let* ((length (nl-llm-gguf-cli--lora-bin-u32 pickle (1+ scan)))
                               (end (+ scan 5 length)))
                          (if (> end (length pickle))
                              (setq scan (1+ scan))
                            (let ((value (decode-coding-string
                                          (substring pickle (+ scan 5) end) 'utf-8 t)))
                              (when (and (null storage-id) (string-match-p "\\`[0-9]+\\'" value))
                                (setq storage-id value))
                              (setq scan end))))))
                     (t (setq scan (1+ scan)))))
                  (unless storage-id
                    (error "gguf-lora: PyTorch tensor storage descriptor is incomplete"))
                  (setq scan (cdr (nl-llm-gguf-cli--lora-bin-int pickle (1+ persistent))))
                  (setq offset (car (nl-llm-gguf-cli--lora-bin-int pickle (1+ persistent))))
                  (let (dimensions done)
                    (while (and (< scan (length pickle)) (not done))
                      (if (memq (aref pickle scan) '(116 134))
                          (setq done t scan (1+ scan))
                        (let ((integer (nl-llm-gguf-cli--lora-bin-int pickle scan)))
                          (push (car integer) dimensions)
                          (setq scan (cdr integer)))))
                    (setq shape (vconcat (nreverse dimensions))))
                  (unless (= (length shape) 2)
                    (error "gguf-lora: PyTorch adapter tensor rank must be two"))
                  (when (memq (aref pickle scan) '(113 114))
                    (setq scan (+ scan (if (= (aref pickle scan) 113) 2 5))))
                  (let* ((stride-0 (car (nl-llm-gguf-cli--lora-bin-int pickle scan)))
                         (stride-1-pair
                          (nl-llm-gguf-cli--lora-bin-int
                           pickle (cdr (nl-llm-gguf-cli--lora-bin-int pickle scan))))
                         (stride-1 (car stride-1-pair)))
                    (setq scan (cdr stride-1-pair))
                    (when (null storage-class)
                      (when (string-match "float8_e[45]m[23]\\(?:fnuz\\|fn\\)?" pickle scan)
                        (setq storage-class (match-string 0 pickle))))
                  (let* ((dtype (nl-llm-gguf-cli--lora-bin-dtype storage-class))
                         (element-bytes (cond ((member dtype '("F16" "BF16")) 2)
                                              ((equal dtype "F64") 8)
                                              ((member dtype '("F8_E4M3" "F8_E5M2"
                                                               "F8_E4M3FNUZ" "F8_E5M2FNUZ")) 1)
                                              (t 4)))
                         (storage (gethash (concat prefix "data/" storage-id) entries))
                         (start (* offset element-bytes))
                         (last-element (+ offset
                                          (* (1- (aref shape 0)) stride-0)
                                          (* (1- (aref shape 1)) stride-1)))
                         (data-end (* element-bytes (1+ last-element)))
                         (data (if (and (= stride-0 (aref shape 1)) (= stride-1 1))
                                   (substring storage start data-end)
                                 (let (pieces)
                                   (dotimes (row (aref shape 0))
                                     (dotimes (column (aref shape 1))
                                       (let ((element (+ offset (* row stride-0)
                                                         (* column stride-1))))
                                         (push (substring storage (* element element-bytes)
                                                          (* (1+ element) element-bytes)) pieces))))
                                   (apply #'concat (nreverse pieces))))))
                    (unless (and storage (<= data-end (length storage)))
                      (error "gguf-lora: PyTorch tensor exceeds its storage"))
                    (unless (gethash name tensors) (push name tensor-order))
                    (puthash name (list :dtype dtype :shape shape :data data) tensors)))
                  (setq next-position persistent)))
              (setq position next-position))))))
    (unless (> (hash-table-count tensors) 0)
      (error "gguf-lora: PyTorch archive has no LoRA tensors"))
    (list :torch-bin t :tensors tensors :order (nreverse tensor-order))))

(defun nl-llm-gguf-cli--lora-safetensors-open (directory)
  "Open the adapter safetensors or PyTorch archive in DIRECTORY."
  (let ((single (expand-file-name "adapter_model.safetensors" directory))
        (index (expand-file-name "adapter_model.safetensors.index.json" directory))
        (bin (expand-file-name "adapter_model.bin" directory)))
    (cond ((file-exists-p single) (nl-llm-gguf-safetensors-open single))
          ((file-exists-p index) (nl-llm-gguf-safetensors-index-open index))
          ((file-exists-p bin) (nl-llm-gguf-cli--lora-bin-open bin))
          (t (error "gguf-lora: adapter safetensors file or index is missing")))))

(defun nl-llm-gguf-cli--lora-safetensors-keys (file)
  "Return adapter tensor names from single or indexed safetensors FILE."
  (if (plist-get file :torch-bin)
      (plist-get file :order)
    (if (nl-llm-gguf-safetensors-index-p file)
      (let (keys)
        (maphash (lambda (key _shard) (push key keys))
                 (nl-llm-gguf-safetensors-index-weight-map file))
        (sort keys #'string<))
      (nl-llm-gguf-safetensors-keys file))))

(defun nl-llm-gguf-cli--lora-safetensors-tensor (file name)
  "Return adapter tensor NAME descriptor from single or indexed FILE."
  (if (plist-get file :torch-bin)
      (gethash name (plist-get file :tensors))
    (if (nl-llm-gguf-safetensors-index-p file)
      (nl-llm-gguf-safetensors-index-tensor file name)
      (nl-llm-gguf-safetensors-tensor file name))))

(defun nl-llm-gguf-cli--lora-safetensors-string (file name)
  "Return adapter tensor NAME bytes from single or indexed FILE."
  (if (plist-get file :torch-bin)
      (plist-get (gethash name (plist-get file :tensors)) :data)
    (if (nl-llm-gguf-safetensors-index-p file)
      (nl-llm-gguf-safetensors-index-string file name)
      (nl-llm-gguf-safetensors-string file name))))

(defun nl-llm-gguf-cli-lora-write (directory base-directory output output-type)
  "Convert supported PEFT LoRA tensors in DIRECTORY to OUTPUT.
OUTPUT-TYPE is one of `f32', `f16', `bf16', or `q8_0'. BASE-DIRECTORY
supplies model config for Llama, Mistral, Qwen2/3, Gemma, and Phi families."
  (let* ((adapter (nl-llm-gguf-cli--hf-json (expand-file-name "adapter_config.json" directory)))
         (base (nl-llm-gguf-cli--hf-json (expand-file-name "config.json" base-directory)))
         (file (nl-llm-gguf-cli--lora-safetensors-open directory))
         (alpha (gethash "lora_alpha" adapter))
         (heads (gethash "num_attention_heads" base))
         (kv-heads (or (gethash "num_key_value_heads" base) heads))
         (tensors nil)
         (records nil))
    (unless (member (gethash "model_type" base) '("llama" "mistral" "qwen2" "qwen2_moe"
                                                    "qwen3" "qwen3_moe" "gemma" "gemma2" "gemma3" "gemma3n"
                                                    "phi3" "phi"))
      (error "gguf-lora: unsupported base architecture %s" (gethash "model_type" base)))
    (unless (memq output-type '(f32 f16 bf16 q8_0))
      (error "gguf-lora: output type must be f32, f16, bf16, or q8_0"))
    (unless (numberp alpha) (error "gguf-lora: adapter_config.json needs numeric lora_alpha"))
    (dolist (name
             (cl-remove-if
              (lambda (tensor-name)
                (and (member (gethash "model_type" base) '("gemma" "gemma2"))
                     (string-match-p
                      "\\`\\(?:base_model\\.\\)?\\(?:model\\.\\)?lm_head\\.lora_[AB]\\.weight\\'"
                      tensor-name)))
              (nl-llm-gguf-cli--lora-safetensors-keys file)))
      (let* ((embedding (string-match
                         "\\`\\(?:base_model\\.\\)?\\(?:model\\.\\)?\\(?:model\\.\\)?embed_tokens\\.lora_embedding_\\([AB]\\)\\'"
                         name))
             (norm-match (and (not embedding)
                              (string-match
                               "\\`\\(?:base_model\\.\\)?\\(?:model\\.\\)?model\\.layers\\.\\([0-9]+\\)\\.\\(input_layernorm\\|post_attention_layernorm\\)\\.weight\\'"
                               name)))
             (output-match (and (not embedding) (not norm-match)
                                (string-match
                                 "\\`\\(?:base_model\\.\\)?\\(?:model\\.\\)?lm_head\\.lora_\\([AB]\\)\\.weight\\'"
                                 name)))
             (projection-match (and (not embedding)
                                    (not norm-match) (not output-match)
                                    (string-match
                                     "\\`\\(?:base_model\\.\\)?\\(?:model\\.\\)?model\\.layers\\.\\([0-9]+\\)\\.\\(self_attn\\|mlp\\)\\.\\(q\\|k\\|v\\|o\\|gate\\|up\\|down\\|fc1\\|fc2\\)\\(?:_proj\\)?\\.lora_\\([AB]\\)\\.weight\\'"
                                     name)))
             (block (and (or projection-match norm-match)
                         (match-string 1 name)))
             (section (cond (embedding "embedding")
                            (norm-match "norm")
                            (output-match "output")
                            (projection-match (match-string 2 name))))
             (projection (if embedding "embedding" (and projection-match (match-string 3 name))))
             (which (and (not norm-match)
                         (downcase (cond (embedding (match-string 1 name))
                                         (output-match (match-string 1 name))
                                         (projection-match (match-string 4 name))))))
             (target (cond (embedding "token_embd")
                           (output-match "output")
                           (norm-match (if (equal (match-string 2 name) "input_layernorm")
                                           "attn_norm" "ffn_norm"))
                           (t
                       (if (equal section "mlp")
                           (cdr (assoc projection '(("gate" . "ffn_gate")
                                                    ("up" . "ffn_up")
                                                    ("down" . "ffn_down")
                                                    ("fc1" . "ffn_up")
                                                    ("fc2" . "ffn_down"))))
                         (if (equal projection "o") "attn_output" (concat "attn_" projection))))))
             (destination (concat (if (or embedding output-match) "" (concat "blk." block ".")) target ".weight"
                                  (if which (concat ".lora_" which) "")))
             (source (nl-llm-gguf-cli--lora-safetensors-tensor file name))
             (shape (plist-get source :shape)))
        (unless (or embedding norm-match output-match projection-match)
          (error "gguf-lora: unsupported adapter tensor name %s" name))
        (unless (member (plist-get source :dtype)
                        '("F32" "F16" "BF16" "F64" "F8_E4M3" "F8_E5M2"
                          "F8_E4M3FNUZ" "F8_E5M2FNUZ"))
          (error "gguf-lora: adapter tensors have an unsupported floating-point dtype"))
        (unless (= (length shape) (if norm-match 1 2))
          (error "gguf-lora: adapter tensor has an invalid rank"))
        (let* ((source-type (intern (downcase (plist-get source :dtype))))
               (raw (nl-llm-gguf-cli--lora-safetensors-string file name))
               (q8-columns (if (and embedding (equal which "a"))
                               (aref shape 0) (if norm-match (aref shape 0) (aref shape 1))))
               (tensor-output-type (if norm-match 'f32
                                     (if (and (eq output-type 'q8_0)
                                            (= (% q8-columns 32) 0))
                                         'q8_0 (if (eq output-type 'q8_0) 'f16 output-type))))
               (element-bytes (if (eq tensor-output-type 'f32) 4 2))
               (data (if (eq tensor-output-type 'q8_0)
                         (let ((f32 (nl-llm-gguf-cli--convert-lora-float-data raw source-type 'f32)))
                           (if (and embedding (equal which "a"))
                               (nl-llm-gguf-cli--quantize-q8-0
                                (nl-llm-gguf-cli--transpose-float-data
                                 f32 (aref shape 0) (aref shape 1) 4)
                                (aref shape 1) (aref shape 0))
                           (nl-llm-gguf-cli--quantize-q8-0
                            f32 (if norm-match 1 (aref shape 0)) q8-columns)))
                       (let ((converted (nl-llm-gguf-cli--convert-lora-float-data
                                         raw source-type tensor-output-type)))
                         (if (and embedding (equal which "a"))
                             (nl-llm-gguf-cli--transpose-float-data
                              converted (aref shape 0) (aref shape 1) element-bytes)
                           converted))))
               (output-dims (cond (norm-match (vector (aref shape 0)))
                                  ((and embedding (equal which "a"))
                                   (vector (aref shape 0) (aref shape 1)))
                                  (t (vector (aref shape 1) (aref shape 0))))))
          (let ((permute-heads (and (member (gethash "model_type" base) '("llama" "mistral"))
                                    (equal section "self_attn")
                                    (cond ((equal projection "q") heads)
                                          ((equal projection "k") kv-heads)))))
           (when (and permute-heads (string-suffix-p ".lora_b" destination))
            (unless (and (integerp permute-heads) (> permute-heads 0)
                         (= (% (aref shape 0) (* permute-heads 2)) 0))
              (error "gguf-lora: projection row count is incompatible with head count"))
            (let ((row-bytes (if (eq tensor-output-type 'q8_0)
                                 (* (/ (aref shape 1) 32) 34)
                               (* (aref shape 1) element-bytes)))
                  (chunk (/ (aref shape 0) (* permute-heads 2))) (pieces nil))
              (dotimes (head permute-heads)
                (dotimes (column chunk)
                  (dotimes (half 2)
                    (let ((row (+ (* (+ (* head 2) half) chunk) column)))
                      (push (substring data (* row row-bytes) (* (1+ row) row-bytes)) pieces)))))
              (setq data (apply #'concat (nreverse pieces)))))
          (push (list :name destination
                      :type (cdr (assq tensor-output-type
                                      '((f32 . 0) (f16 . 1) (bf16 . 30) (q8_0 . 8))))
                      :dims output-dims
                      :data data) tensors)))))
    (setq tensors (nreverse tensors))
    (let ((pairs (make-hash-table :test 'equal)))
      (dolist (tensor tensors)
        (let ((name (plist-get tensor :name)))
          (when (string-match "\\`\\(.*\\)\\.lora_\\([ab]\\)\\'" name)
           (let* ((key (match-string 1 name))
                 (which (if (equal (match-string 2 name) "a") :a :b))
                 (pair (or (gethash key pairs) (list :name key))))
            (when (plist-get pair which)
              (error "gguf-lora: duplicate mapped A/B tensor %s" name))
            (puthash key (plist-put pair which tensor) pairs)))))
      (maphash
       (lambda (key pair)
         (let ((a (plist-get pair :a)) (b (plist-get pair :b)))
           (unless (and a b
                        (if (equal key "token_embd.weight")
                            (= (aref (plist-get a :dims) 0)
                               (aref (plist-get b :dims) 0))
                          (= (aref (plist-get a :dims) 1)
                             (aref (plist-get b :dims) 0))))
             (error "gguf-lora: incomplete or incompatible A/B pair %s" key))))
       pairs))
    (setq records
          (list (list "general.architecture" 8
                      (if (member (gethash "model_type" base) '("llama" "mistral"))
                          "llama"
                        (if (equal (gethash "model_type" base) "phi")
                            "phi2"
                          (if (equal (gethash "model_type" base) "qwen2_moe")
                              "qwen2moe"
                            (if (equal (gethash "model_type" base) "qwen3_moe")
                                "qwen3moe" (gethash "model_type" base))))))
                (list "general.type" 8 "adapter")
                (list "adapter.type" 8 "lora")
                (list "general.name" 8 (capitalize (replace-regexp-in-string "[-_]" " " (file-name-nondirectory (directory-file-name directory)))))
                (list "adapter.lora.alpha" 6 alpha)
                (list "general.quantization_version" 4 2)))
    (when (gethash "alora_invocation_tokens" adapter)
      (setq records
            (append (butlast records)
                    (list (list "adapter.alora.invocation_tokens" 9
                                (cons 4 (gethash "alora_invocation_tokens" adapter)))
                          (car (last records))))))
    (nl-llm-gguf-write-new output records tensors 3 32)))

(defun nl-llm-gguf-cli-lora-f32 (directory base-directory output)
  "Convert one supported LoRA adapter to F32 OUTPUT."
  (nl-llm-gguf-cli-lora-write directory base-directory output 'f32))

(defun nl-llm-gguf-cli-lora-f16 (directory base-directory output)
  "Convert one supported LoRA adapter to F16 OUTPUT."
  (nl-llm-gguf-cli-lora-write directory base-directory output 'f16))

(defun nl-llm-gguf-cli-lora-bf16 (directory base-directory output)
  "Convert one supported LoRA adapter to BF16 OUTPUT."
  (nl-llm-gguf-cli-lora-write directory base-directory output 'bf16))

(defun nl-llm-gguf-cli-lora-q8-0 (directory base-directory output)
  "Convert one supported LoRA adapter with Q8_0 policy to OUTPUT."
  (nl-llm-gguf-cli-lora-write directory base-directory output 'q8_0))

(defun nl-llm-gguf-cli-main (&optional arguments)
  "Run the GGUF split/merge command with ARGUMENTS."
  (catch 'finished
    (let ((args (or arguments
                  (if (equal (car command-line-args-left) "--")
                      (cdr command-line-args-left) command-line-args-left)))
        (operation nil) (max-tensors 128) (max-bytes nil)
        (max-tensors-set nil) (no-first nil) (dry-run nil)
        (delete-splits nil) (report nil) (no-layer nil) (set-metadata nil)
        (force nil) (dry-set nil) (dump-json nil) (dump-array nil) (no-tensors nil)
        (dump-markdown nil)
        (hf-directory nil) (hf-output nil) (hf-model-name nil)
        (lora-directory nil) (lora-base nil) (lora-output nil) (lora-outtype 'f32)
        (new-input nil) (new-output nil)
        (new-replacements nil) (new-removals nil) (chat-template nil)
        (chat-config nil) (chat-file nil) (specials nil) (special-ids nil)
        (positional nil))
    (while (and args (string-prefix-p "--" (car args)))
      (let ((option (replace-regexp-in-string "_" "-" (pop args))))
        (cond
         ((equal option "--help")
          (princ "Usage: gguf.el [--merge] [--split-max-tensors N|--split-max-size NM] [--no-tensor-first-split] [--dry-run] IN OUT\n")
          (throw 'finished t))
         ((equal option "--version")
          (princ "llama.cpp b13726 GGUF split port\n")
          (throw 'finished t))
         ((equal option "--split")
          (when (eq operation 'merge) (error "gguf-split: --split and --merge conflict"))
          (setq operation 'split))
         ((equal option "--merge")
          (when (eq operation 'split) (error "gguf-split: --split and --merge conflict"))
          (setq operation 'merge))
         ((equal option "--dry-run") (setq dry-set t dry-run t))
         ((equal option "--delete-splits") (setq delete-splits t))
         ((equal option "--data-offset") (setq report 'data-offset))
         ((equal option "--dump") (setq report 'dump))
         ((equal option "--json") (setq report 'dump dump-json t))
         ((equal option "--json-array") (setq report 'dump dump-json t dump-array t))
         ((equal option "--markdown") (setq report 'dump dump-markdown t))
         ((equal option "--no-tensors") (setq no-tensors t))
         ((equal option "--data-alignment") (setq report 'data-alignment))
         ((equal option "--hash") (setq report 'hash))
         ((equal option "--no-layer") (setq no-layer t))
         ((equal option "--set-metadata") (setq set-metadata t))
         ((equal option "--new-metadata")
          (unless (>= (length args) 2) (error "gguf-new-metadata: expected input and output"))
          (setq new-input (pop args) new-output (pop args)))
         ((equal option "--convert-hf-metadata")
          (unless (>= (length args) 2) (error "gguf-hf: expected model directory and output"))
          (setq hf-directory (pop args) hf-output (pop args)))
         ((equal option "--model-name")
          (unless args (error "gguf-hf: missing value for --model-name"))
          (setq hf-model-name (pop args)))
         ((member option '("--convert-lora-f32" "--convert-lora-f16"
                           "--convert-lora-bf16" "--convert-lora-q8-0"))
          (unless (>= (length args) 3) (error "gguf-lora: expected adapter directory, base directory, output"))
          (setq lora-outtype (cond ((equal option "--convert-lora-f16") 'f16)
                                   ((equal option "--convert-lora-bf16") 'bf16)
                                   ((equal option "--convert-lora-q8-0") 'q8_0)
                                   (t 'f32))
                lora-directory (pop args) lora-base (pop args) lora-output (pop args)))
         ((member option '("--general-name" "--general-description" "--pre-tokenizer"))
          (unless args (error "gguf-new-metadata: missing value for %s" option))
          (let ((key (cond ((equal option "--general-name") "general.name")
                           ((equal option "--general-description") "general.description")
                           (t "tokenizer.ggml.pre"))))
            (setq new-replacements (assq-delete-all key new-replacements))
            (setq new-replacements (append new-replacements (list (cons key (pop args)))))))
         ((equal option "--remove-metadata")
          (unless args (error "gguf-new-metadata: missing key for --remove-metadata"))
          (push (pop args) new-removals))
         ((equal option "--chat-template")
          (unless args (error "gguf-new-metadata: missing chat template"))
          (setq chat-template (pop args)))
         ((equal option "--chat-template-file")
          (unless args (error "gguf-new-metadata: missing template file"))
          (setq chat-file (pop args)))
         ((equal option "--chat-template-config")
          (unless args (error "gguf-new-metadata: missing config file"))
          (setq chat-config (pop args)))
         ((member option '("--special-token" "--special-token-by-id"))
          (unless (>= (length args) 2)
            (error "gguf-new-metadata: expected special token name and value"))
          (let ((item (list (pop args) (pop args))))
            (if (equal option "--special-token") (push item specials)
              (push item special-ids))))
         ((equal option "--force") (setq force t))
         ((equal option "--dry-run") (setq dry-set t dry-run t))
         ((equal option "--no-tensor-first-split") (setq no-first t))
         ((equal option "--split-max-tensors")
          (unless args (error "gguf-split: missing value for --split-max-tensors"))
          (when max-bytes (error "gguf-split: split limits conflict"))
          (setq max-tensors-set t)
          (let ((value (pop args)))
            (setq max-tensors
                  (if (string-match "\\`[ \t]*\\([+-]?[0-9]+\\)" value)
                      (string-to-number (match-string 1 value)) 0)))
          )
         ((equal option "--split-max-size")
          (unless args (error "gguf-split: missing value for --split-max-size"))
          (when max-tensors-set (error "gguf-split: split limits conflict"))
          (setq max-bytes (nl-llm-gguf-cli--size (pop args))))
         (t (error "gguf-split: unknown argument %s" option)))))
    (setq positional args)
    (cond
     (lora-directory
      (when positional (error "gguf-lora: unexpected positional arguments"))
      (nl-llm-gguf-cli-lora-write lora-directory lora-base lora-output lora-outtype))
     (hf-directory
      (when positional (error "gguf-hf: unexpected positional arguments"))
      (nl-llm-gguf-cli-hf-metadata hf-directory hf-output hf-model-name))
     (new-input
      (when positional (error "gguf-new-metadata: unexpected positional arguments"))
      (let ((replacements new-replacements))
        (when chat-config
          (let* ((config (json-parse-string
                          (with-temp-buffer (insert-file-contents chat-config) (buffer-string))
                          :object-type 'hash-table :array-type 'list))
                 (template (gethash "chat_template" config)))
            (when template
              (setq replacements (nl-llm-gguf-cli--set-chat-template replacements template)))))
        (when chat-file
          (setq replacements
                (nl-llm-gguf-cli--set-chat-template
                 replacements (with-temp-buffer (insert-file-contents chat-file) (buffer-string)))))
        (when chat-template
          (setq replacements
                (nl-llm-gguf-cli--set-chat-template
                 replacements (if (string-prefix-p "[" chat-template)
                                  (json-parse-string chat-template :object-type 'hash-table :array-type 'list)
                                chat-template))))
        (dolist (item (nreverse specials))
          (let ((resolved (nl-llm-gguf-cli--special-token-id
                           new-input (car item) (cadr item) nil)))
            (setq replacements
                  (nl-llm-gguf-cli--replace-alist
                   replacements (car resolved) (cdr resolved)))))
        (dolist (item (nreverse special-ids))
          (let ((resolved (nl-llm-gguf-cli--special-token-id
                           new-input (car item) (cadr item) t)))
            (setq replacements
                  (nl-llm-gguf-cli--replace-alist replacements (car resolved) (cdr resolved)))))
        (nl-llm-gguf-cli-new-metadata new-input new-output replacements
                                      (nreverse new-removals) force)))
     (set-metadata
      (unless (= (length positional) 3)
        (error "gguf-set-metadata: expected FILE KEY VALUE"))
      (nl-llm-gguf-cli-set-metadata (nth 0 positional) (nth 1 positional)
                                    (nth 2 positional) dry-set force))
     (report
      (unless (= (length positional) 1)
        (error "gguf-dump: expected one input path"))
      (cond
       ((eq report 'hash) (nl-llm-gguf-cli-hash (car positional) no-layer))
       ((or (eq report 'dump) dump-json)
        (if dump-markdown
            (nl-llm-gguf-cli-dump-markdown (car positional) no-tensors)
          (if dump-json
            (nl-llm-gguf-cli-dump-json (car positional) dump-array no-tensors)
            (nl-llm-gguf-cli-dump-text (car positional) no-tensors))))
       (t
        (let ((gguf (nl-llm-gguf-open (car positional))))
          (princ (format "%d\n" (if (eq report 'data-offset)
                                       (nl-llm-gguf-data-at gguf)
                                     (nl-llm-gguf-alignment gguf))))))))
     (t
      (unless (= (length positional) 2)
        (error "gguf-split: expected input and output paths"))
      (if (eq operation 'merge)
          (nl-llm-gguf-cli-merge (car positional) (cadr positional) dry-run delete-splits)
        (when (= max-tensors 0) (error "gguf-split: max tensor count must not be zero"))
        (nl-llm-gguf-cli-split (car positional) (cadr positional)
                               max-tensors max-bytes no-first dry-run)))))))

(provide 'nl-llm-gguf-cli)

(when (and noninteractive command-line-args-left
           (member (car command-line-args-left)
                   '("--merge" "--split" "--split-max-tensors"
                     "--split_max_tensors" "--split-max-size" "--split_max_size"
                     "--no-tensor-first-split" "--delete-splits"
                     "--data-offset" "--data-alignment" "--hash" "--no-layer"
                     "--dump" "--json" "--json-array" "--no-tensors"
                     "--set-metadata" "--new-metadata" "--general-name"
                     "--general-description" "--pre-tokenizer" "--remove-metadata" "--chat-template"
                     "--chat-template-file" "--chat-template-config"
                     "--special-token" "--special-token-by-id" "--convert-hf-metadata"
                     "--convert-lora-f32" "--convert-lora-f16" "--convert-lora-bf16"
                     "--convert-lora-q8-0"
                     "--model-name" "--force"
                     "--dry-run" "--help" "--version")))
  (nl-llm-gguf-cli-main))

;;; gguf.el ends here
