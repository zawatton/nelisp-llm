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
                 (nl-llm-gguf-tensor-order gguf))))
    new-value))
)
(defun nl-llm-gguf-cli-new-metadata (input output replacements removals)
  "Copy INPUT to OUTPUT with string REPLACEMENTS and removed REMOVALS.
REPLACEMENTS is an alist of metadata key to string value."
  (when (equal (expand-file-name input) (expand-file-name output))
    (error "gguf-new-metadata: input and output must differ"))
  (when (file-exists-p output) (error "gguf-new-metadata: output exists"))
  (let* ((gguf (nl-llm-gguf-open input))
         (architecture (nl-llm-gguf-get gguf "general.architecture"))
         (remaining (copy-tree replacements))
         (fields (list (nl-llm-gguf-write-field "general.architecture" 8 architecture))))
    (dolist (key (nl-llm-gguf-keys gguf))
      (unless (or (equal key "general.architecture")
                  (string-prefix-p "GGUF." key)
                  (member key removals))
        (let ((replacement (assoc key remaining)))
          (if replacement
              (progn
                (setq fields (append fields (list (nl-llm-gguf-write-field key 8 (cdr replacement)))))
                (setq remaining (delq replacement remaining)))
            (setq fields (append fields (list (gethash key (nl-llm-gguf-metadata-raw gguf)))))))))
    (dolist (replacement remaining)
      (setq fields (append fields (list (nl-llm-gguf-write-field (car replacement) 8 (cdr replacement))))))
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

(defun nl-llm-gguf-cli-main (&optional arguments)
  "Run the GGUF split/merge command with ARGUMENTS."
  (catch 'finished
    (let ((args (or arguments
                  (if (equal (car command-line-args-left) "--")
                      (cdr command-line-args-left) command-line-args-left)))
        (operation nil) (max-tensors 128) (max-bytes nil)
        (max-tensors-set nil) (no-first nil) (dry-run nil)
        (delete-splits nil) (report nil) (no-layer nil) (set-metadata nil)
        (force nil) (dry-set nil) (new-input nil) (new-output nil)
        (new-replacements nil) (new-removals nil) (positional nil))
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
         ((equal option "--data-alignment") (setq report 'data-alignment))
         ((equal option "--hash") (setq report 'hash))
         ((equal option "--no-layer") (setq no-layer t))
         ((equal option "--set-metadata") (setq set-metadata t))
         ((equal option "--new-metadata")
          (unless (>= (length args) 2) (error "gguf-new-metadata: expected input and output"))
          (setq new-input (pop args) new-output (pop args)))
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
    (if new-input
        (progn
          (when positional (error "gguf-new-metadata: unexpected positional arguments"))
          (nl-llm-gguf-cli-new-metadata new-input new-output new-replacements (nreverse new-removals)))
      (if set-metadata
        (progn
          (unless (= (length positional) 3) (error "gguf-set-metadata: expected FILE KEY VALUE"))
          (nl-llm-gguf-cli-set-metadata (nth 0 positional) (nth 1 positional)
                                        (nth 2 positional) dry-set force))
      (if report
        (progn
          (unless (= (length positional) 1)
            (error "gguf-dump: expected one input path"))
          (if (eq report 'hash)
              (nl-llm-gguf-cli-hash (car positional) no-layer)
            (let ((gguf (nl-llm-gguf-open (car positional))))
              (princ (format "%d\n" (if (eq report 'data-offset)
                                           (nl-llm-gguf-data-at gguf)
                                         (nl-llm-gguf-alignment gguf)))))))
      (unless (= (length positional) 2) (error "gguf-split: expected input and output paths"))
      (if (eq operation 'merge)
        (progn (nl-llm-gguf-cli-merge (car positional) (cadr positional) dry-run delete-splits) nil)
      (when (= max-tensors 0) (error "gguf-split: max tensor count must not be zero"))
      (nl-llm-gguf-cli-split (car positional) (cadr positional)
                             max-tensors max-bytes no-first dry-run)
      nil)))))))

(provide 'nl-llm-gguf-cli)

(when (and noninteractive command-line-args-left
           (member (car command-line-args-left)
                   '("--merge" "--split" "--split-max-tensors"
                     "--split_max_tensors" "--split-max-size" "--split_max_size"
                     "--no-tensor-first-split" "--delete-splits"
                     "--data-offset" "--data-alignment" "--hash" "--no-layer"
                     "--set-metadata" "--new-metadata" "--general-name"
                     "--general-description" "--pre-tokenizer" "--remove-metadata" "--force"
                     "--dry-run" "--help" "--version")))
  (nl-llm-gguf-cli-main))

;;; gguf.el ends here
