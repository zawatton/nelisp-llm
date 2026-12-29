;;; nl-llm-gguf.el --- read GGUF model containers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)
(require 'subr-x)
(require 'json)

(cl-defstruct (nl-llm-gguf (:constructor nl-llm-gguf--make))
  file size version alignment metadata metadata-types metadata-raw metadata-order
  tensor-index tensor-order data-at overrides)

(cl-defstruct (nl-llm-gguf-override (:constructor nl-llm-gguf-override--make))
  key type value)

(cl-defstruct (nl-llm-gguf-safetensors (:constructor nl-llm-gguf-safetensors--make))
  file data-start tensors metadata)

(cl-defstruct (nl-llm-gguf-safetensors-index (:constructor nl-llm-gguf-safetensors-index--make))
  directory weight-map shards)

(defun nl-llm-gguf--safetensors-byte-size (dtype shape)
  "Return the byte size for safetensors DTYPE and SHAPE, or signal an error."
  (let* ((bits (cdr (assoc dtype
                           '(("BOOL" . 8) ("U8" . 8) ("I8" . 8)
                             ("F8_E5M2" . 8) ("F8_E4M3" . 8)
                             ("F8_E8M0" . 8) ("F8_E4M3FNUZ" . 8)
                             ("F8_E5M2FNUZ" . 8)
                             ("I16" . 16) ("U16" . 16) ("F16" . 16)
                             ("BF16" . 16)
                             ("I32" . 32) ("U32" . 32) ("F32" . 32)
                             ("F4" . 4) ("F6_E2M3" . 6) ("F6_E3M2" . 6)
                             ("I64" . 64) ("U64" . 64) ("F64" . 64)
                             ("C64" . 64)))))
         (elements 1))
    (unless bits (error "nl-llm-gguf: unknown safetensors dtype %s" dtype))
    (dolist (dimension shape)
      (setq elements (* elements dimension)))
    (when (and (< bits 8) (/= (% (* elements bits) 8) 0))
      (error "nl-llm-gguf: safetensors sub-byte tensor has a partial byte"))
    (/ (* elements bits) 8)))

(defun nl-llm-gguf-safetensors-open (file)
  "Open safetensors FILE and validate its JSON header and data ranges."
  (let* ((size (file-attribute-size (file-attributes file)))
         (header-size (nl-llm-gguf--uint file 0 8)))
    (when (or (< size 8) (> header-size (- size 8)) (> header-size (* 100 1024 1024)))
      (error "nl-llm-gguf: invalid safetensors header length"))
    (let* ((header (json-parse-string
                    (decode-coding-string
                     (nl-llm-gguf--read file 8 header-size) 'utf-8 t)
                    :object-type 'hash-table :array-type 'list))
           (data-start (+ 8 header-size))
           (data-size (- size data-start))
           (tensors (make-hash-table :test 'equal))
           (metadata (gethash "__metadata__" header))
           (ranges nil))
      (unless (or (null metadata) (eq metadata :null) (hash-table-p metadata))
        (error "nl-llm-gguf: safetensors metadata is not an object"))
      (when (hash-table-p metadata)
        (maphash (lambda (key value)
                   (unless (and (stringp key) (stringp value))
                     (error "nl-llm-gguf: safetensors metadata values must be strings")))
                 metadata))
      (maphash
       (lambda (name entry)
         (unless (equal name "__metadata__")
           (let* ((dtype (gethash "dtype" entry))
                  (shape (gethash "shape" entry))
                  (offsets (gethash "data_offsets" entry)))
             (unless (and (stringp dtype) (listp shape) (= (length offsets) 2)
                          (cl-every (lambda (dimension) (and (integerp dimension) (>= dimension 0))) shape)
                          (cl-every (lambda (offset) (and (integerp offset) (>= offset 0))) offsets))
               (error "nl-llm-gguf: invalid safetensors descriptor %s" name))
             (let ((start (car offsets)) (end (cadr offsets)))
               (unless (and (<= start end) (<= end data-size))
                 (error "nl-llm-gguf: safetensors range outside data for %s" name))
               (unless (= (- end start) (nl-llm-gguf--safetensors-byte-size dtype shape))
                 (error "nl-llm-gguf: safetensors shape or dtype size mismatch for %s" name))
               (push (cons start end) ranges)
               (puthash name (list :dtype dtype :shape (vconcat shape)
                                   :offset start :bytes (- end start) :file file
                                   :data-start data-start) tensors)))))
       header)
      (setq ranges
            (sort ranges
                  (lambda (a b)
                    (or (< (car a) (car b))
                        (and (= (car a) (car b)) (< (cdr a) (cdr b)))))))
      (let ((previous 0))
        (dolist (range ranges)
          (unless (= (car range) previous)
            (error "nl-llm-gguf: safetensors data ranges have a gap or overlap"))
          (setq previous (cdr range))))
      (unless (= (or (and ranges (cdar (last ranges))) 0) data-size)
        (error "nl-llm-gguf: safetensors data is not fully covered"))
      (nl-llm-gguf-safetensors--make :file file :data-start data-start
                                      :tensors tensors :metadata metadata))))

(defun nl-llm-gguf-safetensors-tensor (file name)
  "Return safetensors descriptor NAME from opened FILE object."
  (gethash name (nl-llm-gguf-safetensors-tensors file)))

(defun nl-llm-gguf-safetensors-keys (file)
  "Return tensor names from opened safetensors FILE object."
  (let (keys)
    (maphash (lambda (key _value) (push key keys)) (nl-llm-gguf-safetensors-tensors file))
    (nreverse keys)))

(defun nl-llm-gguf-safetensors-string (file name &optional start bytes)
  "Read BYTES from safetensors tensor NAME beginning at START."
  (let* ((tensor (or (nl-llm-gguf-safetensors-tensor file name)
                     (error "nl-llm-gguf: unknown safetensors tensor %s" name)))
         (start (or start 0))
         (count (or bytes (- (plist-get tensor :bytes) start))))
    (unless (and (>= start 0) (>= count 0) (<= (+ start count) (plist-get tensor :bytes)))
      (error "nl-llm-gguf: safetensors range outside %s" name))
    (nl-llm-gguf--read (nl-llm-gguf-safetensors-file file)
                       (+ (plist-get tensor :data-start) (plist-get tensor :offset) start) count)))

(defun nl-llm-gguf-safetensors-index-open (file)
  "Open Hugging Face safetensors sharded index FILE."
  (let* ((index (json-parse-string (with-temp-buffer
                                     (insert-file-contents file)
                                     (buffer-string))
                                   :object-type 'hash-table :array-type 'list))
         (weight-map (gethash "weight_map" index)))
    (unless (hash-table-p weight-map)
      (error "nl-llm-gguf: safetensors index has no weight_map"))
    (nl-llm-gguf-safetensors-index--make
     :directory (file-name-directory (expand-file-name file))
     :weight-map weight-map :shards (make-hash-table :test 'equal))))

(defun nl-llm-gguf-safetensors-index-tensor (index name)
  "Return NAME descriptor from sharded safetensors INDEX, or nil."
  (let* ((shard (gethash name (nl-llm-gguf-safetensors-index-weight-map index)))
         (files (nl-llm-gguf-safetensors-index-shards index)))
    (when shard
      (let ((file (or (gethash shard files)
                      (let ((opened (nl-llm-gguf-safetensors-open
                                     (expand-file-name shard
                                                       (nl-llm-gguf-safetensors-index-directory index)))))
                        (puthash shard opened files)
                        opened))))
        (nl-llm-gguf-safetensors-tensor file name)))))

(defun nl-llm-gguf-safetensors-index-string (index name &optional start bytes)
  "Read bytes from tensor NAME through sharded safetensors INDEX."
  (let* ((tensor (or (nl-llm-gguf-safetensors-index-tensor index name)
                     (error "nl-llm-gguf: unknown indexed tensor %s" name)))
         (start (or start 0))
         (count (or bytes (- (plist-get tensor :bytes) start))))
    (unless (and (>= start 0) (>= count 0) (<= (+ start count) (plist-get tensor :bytes)))
      (error "nl-llm-gguf: indexed safetensors range outside %s" name))
    (nl-llm-gguf--read (plist-get tensor :file)
                       (+ (plist-get tensor :data-start) (plist-get tensor :offset) start) count)))

(defun nl-llm-gguf--csv-fields (string)
  "Split STRING as common.cpp's quoted CSV row parser does."
  (let ((i 0) (length (length string)) (quoted nil) (chars nil) (fields nil))
    (while (< i length)
      (let ((char (aref string i)))
        (cond
         ((= char ?\")
          (if quoted
              (if (and (< (1+ i) length) (= (aref string (1+ i)) ?\"))
                  (progn (push ?\" chars) (setq i (1+ i)))
                (setq quoted nil))
            (if chars (push ?\" chars) (setq quoted t))))
         ((and (= char ?,) (not quoted))
          (push (apply #'string (nreverse chars)) fields)
          (setq chars nil))
         (t (push char chars))))
      (setq i (1+ i)))
    (push (apply #'string (nreverse chars)) fields)
    (nreverse fields)))

(defun nl-llm-gguf--c-atol (string)
  "Parse STRING with the decimal-prefix behavior of C `atol'."
  (if (string-match "\\`[ \t\n\r\f\v]*\\([+-]?[0-9]+\\)" string)
      (let ((number (string-to-number (match-string 1 string))))
        (max -9223372036854775808 (min 9223372036854775807 number)))
    0))

(defun nl-llm-gguf--c-atof (string)
  "Parse STRING with the common finite-prefix behavior of C `atof'."
  (let ((trimmed (string-trim-left string)))
    (cond
     ((string-match "\\`[+-]?\\(?:inf\\|infinity\\)" (downcase trimmed))
      (if (string-prefix-p "-" trimmed) -1.0e+INF 1.0e+INF))
     ((string-match "\\`[+-]?nan\\(?:([^)]*)\\)?" (downcase trimmed)) 0.0e+NaN)
     (t (let ((number (string-to-number trimmed)))
          (if (numberp number) (float number) 0.0))))))

(defun nl-llm-gguf-parse-override (entry)
  "Parse one b13726 KEY=TYPE:VALUE override ENTRY, or return nil if invalid."
  (let ((separator (string-match "=" entry)))
    (when separator
      (let* ((key (substring entry 0 separator))
             (raw (substring entry (1+ separator)))
             (key-bytes (encode-coding-string key 'utf-8 t)))
        (when (< (length key-bytes) 128)
          (cond
           ((string-prefix-p "int:" raw)
            (nl-llm-gguf-override--make
             :key key :type 'int :value (nl-llm-gguf--c-atol (substring raw 4))))
           ((string-prefix-p "float:" raw)
            (nl-llm-gguf-override--make
             :key key :type 'float :value (nl-llm-gguf--c-atof (substring raw 6))))
           ((string-prefix-p "bool:" raw)
            (let ((value (substring raw 5)))
              (cond ((equal value "true")
                     (nl-llm-gguf-override--make :key key :type 'bool :value t))
                    ((equal value "false")
                     (nl-llm-gguf-override--make :key key :type 'bool :value nil)))))
           ((string-prefix-p "str:" raw)
            (let* ((value (substring raw 4))
                   (bytes (encode-coding-string value 'utf-8 t)))
              (when (<= (length bytes) 127)
                (nl-llm-gguf-override--make :key key :type 'str :value value))))))))))

(defun nl-llm-gguf-parse-overrides (string)
  "Parse comma-separated STRING using b13726 `--override-kv' syntax.
Return a list of `nl-llm-gguf-override' records in input order."
  (mapcar (lambda (entry)
            (or (nl-llm-gguf-parse-override entry)
                (error "Invalid type for KV override: %s" entry)))
          (nl-llm-gguf--csv-fields string)))

(defun nl-llm-gguf--read (file pos count)
  "Read COUNT literal bytes from FILE at POS, or signal on truncation."
  (when (or (< pos 0) (< count 0) (> (+ pos count) (file-attribute-size (file-attributes file))))
    (error "nl-llm-gguf: truncated file at byte %d" pos))
  (with-temp-buffer
    (set-buffer-multibyte nil)
    (let ((coding-system-for-read 'binary))
      (insert-file-contents-literally file nil pos (+ pos count)))
    (let ((s (buffer-substring-no-properties (point-min) (point-max))))
      (unless (= (length s) count) (error "nl-llm-gguf: truncated file at byte %d" pos))
      s)))

(defun nl-llm-gguf--uint (file pos n)
  "Read an unsigned little-endian N-byte integer from FILE at POS."
  (let ((s (nl-llm-gguf--read file pos n)) (v 0))
    (let ((i 0)) (while (< i n) (setq v (+ v (ash (aref s i) (* 8 i))) i (1+ i))) v)))

(defun nl-llm-gguf--uint-bytes (data pos n)
  "Decode N little-endian bytes from DATA at POS."
  (let ((value 0) (i 0))
    (while (< i n)
      (setq value (+ value (ash (aref data (+ pos i)) (* 8 i))) i (1+ i)))
    value))

(defun nl-llm-gguf--scalar-bytes (data pos type)
  "Decode a scalar TYPE from in-memory DATA at POS."
  (if (= type 8)
      (let* ((size (nl-llm-gguf--uint-bytes data pos 8))
             (start (+ pos 8)))
        (cons (decode-coding-string (substring data start (+ start size)) 'utf-8-unix t)
              (+ start size)))
    (let* ((size (aref [1 1 2 2 4 4 4 1 8 0 8 8 8] type))
           (raw (nl-llm-gguf--uint-bytes data pos size))
           (value (pcase type
                    (0 raw) (1 (if (> raw 127) (- raw 256) raw))
                    (2 raw) (3 (if (> raw 32767) (- raw 65536) raw))
                    (4 raw) (5 (if (> raw 2147483647) (- raw 4294967296) raw))
                    (6 (let* ((e (logand (ash raw -23) 255)) (m (logand raw #x7fffff))
                              (mag (cond ((= e 255) (if (= m 0) 1.0e+INF 0.0e+NaN))
                                         ((= e 0) (* (/ m 8388608.0) (expt 2.0 -126)))
                                         (t (* (+ 1.0 (/ m 8388608.0)) (expt 2.0 (- e 127)))))))
                         (if (zerop (logand raw #x80000000)) mag (- mag))))
                    (7 (/= raw 0))
                    (10 raw) (11 (if (> raw 9223372036854775807)
                                     (- raw 18446744073709551616) raw))
                    (12 (let* ((e (logand (ash raw -52) 2047)) (m (logand raw #xfffffffffffff))
                               (mag (cond ((= e 2047) (if (= m 0) 1.0e+INF 0.0e+NaN))
                                          ((= e 0) (* (/ m 4503599627370496.0) (expt 2.0 -1022)))
                                          (t (* (+ 1.0 (/ m 4503599627370496.0)) (expt 2.0 (- e 1023)))))))
                          (if (zerop (logand raw #x8000000000000000)) mag (- mag))))
                    (_ (error "nl-llm-gguf: invalid metadata type %d" type)))))
      (cons value (+ pos size)))))

(defun nl-llm-gguf--str (file pos)
  "Read a GGUF string at POS; return (STRING . NEXT-POS)."
  (let* ((n (nl-llm-gguf--uint file pos 8)) (at (+ pos 8)))
    (when (> n (* 1024 1024 1024)) (error "nl-llm-gguf: excessive string length"))
    ;; GGUF strings are byte-exact UTF-8; generic utf-8 performs EOL
    ;; detection and would turn a literal CR vocabulary byte into LF.
    (cons (decode-coding-string (nl-llm-gguf--read file at n) 'utf-8-unix t)
          (+ at n))))

(defun nl-llm-gguf--scalar (file pos type)
  "Decode a scalar metadata value TYPE at POS; return (VALUE . NEXT-POS)."
  (if (= type 8)
      (nl-llm-gguf--str file pos)
    (let* ((bytes (aref [1 1 2 2 4 4 4 1 8 0 8 8 8] type))
           (u (nl-llm-gguf--uint file pos bytes))
           (value
            (pcase type
              (0 u) (1 (if (> u 127) (- u 256) u))
              (2 u) (3 (if (> u 32767) (- u 65536) u))
              (4 u) (5 (if (> u 2147483647) (- u 4294967296) u))
              (6 (let* ((e (logand (ash u -23) 255))
                        (m (logand u #x7fffff))
                        (mag (cond
                              ((= e 255) (if (= m 0) 1.0e+INF 0.0e+NaN))
                              ((= e 0) (* (/ m 8388608.0) (expt 2.0 -126)))
                              (t (* (+ 1.0 (/ m 8388608.0)) (expt 2.0 (- e 127)))))))
                   (if (zerop (logand u #x80000000)) mag (- mag))))
              (7 (/= u 0))
              (10 u) (11 (if (> u 9223372036854775807)
                             (- u 18446744073709551616) u))
              (12 (let* ((e (logand (ash u -52) 2047))
                         (m (logand u #xfffffffffffff))
                         (mag (cond
                               ((= e 2047) (if (= m 0) 1.0e+INF 0.0e+NaN))
                               ((= e 0) (* (/ m 4503599627370496.0) (expt 2.0 -1022)))
                               (t (* (+ 1.0 (/ m 4503599627370496.0)) (expt 2.0 (- e 1023)))))))
                    (if (zerop (logand u #x8000000000000000)) mag (- mag))))
              (_ (error "nl-llm-gguf: invalid metadata type %d" type)))))
      (cons value (+ pos bytes)))))

(defun nl-llm-gguf--string-array-end (file pos count)
  "Skip COUNT string values in FILE from POS using bounded buffered reads."
  (let ((index 0) (size (file-attribute-size (file-attributes file))))
    (while (< index count)
      (when (> (+ pos 8) size) (error "nl-llm-gguf: truncated array string length"))
      (let* ((bytes (nl-llm-gguf--read file pos (min 65536 (- size pos))))
             (cursor 0) (advanced nil))
        (while (and (< index count) (not advanced) (<= (+ cursor 8) (length bytes)))
          (let* ((length (nl-llm-gguf--uint-bytes bytes cursor 8))
                 (end (+ cursor 8 length)))
            (when (> (+ pos end) size) (error "nl-llm-gguf: truncated array string"))
            (if (<= end (length bytes))
                (setq cursor end index (1+ index))
              (setq pos (+ pos end) index (1+ index) advanced t))))
        (unless advanced (setq pos (+ pos cursor)))))
    pos))

(defun nl-llm-gguf--value (file pos type)
  "Read metadata value TYPE at POS; return (VALUE . NEXT-POS)."
  (if (/= type 9)
      (nl-llm-gguf--scalar file pos type)
    (let* ((elem (nl-llm-gguf--uint file pos 4))
           (n (nl-llm-gguf--uint file (+ pos 4) 8))
           (at (+ pos 12)))
      (when (or (> elem 12) (= elem 9) (> n 1073741824))
        (error "nl-llm-gguf: invalid array type or length"))
      (let* ((end (if (= elem 8)
                      (nl-llm-gguf--string-array-end file at n)
                    (+ at (* n (aref [1 1 2 2 4 4 4 1 8 0 8 8 8] elem))))))
        (cons (list :gguf-array elem n at end) end)))))

(defconst nl-llm-gguf--tensor-types
  '((0 1 4) (1 1 2) (2 32 18) (3 32 20) (6 32 22) (7 32 24)
    (8 32 34) (9 32 36) (10 256 84) (11 256 110) (12 256 144)
    (13 256 176) (14 256 210) (15 256 292) (16 256 66) (17 256 74)
    (18 256 98) (19 256 50) (20 32 18) (21 256 110) (22 256 82)
    (23 256 136) (24 1 1) (25 1 2) (26 1 4) (27 1 8) (28 1 8)
    (29 256 56) (30 1 2) (34 256 54) (35 256 66) (39 32 17)
    (40 64 36) (41 128 18) (42 64 18) (43 1 1) (143 128 28))
  "b13726 GGML tensor type IDs mapped to (ID BLOCK-ELEMENTS BLOCK-BYTES).")

(defun nl-llm-gguf--tensor-bytes (type dims name)
  "Return tensor byte size for TYPE and DIMS, validating NAME's shape."
  (let ((spec (assq type nl-llm-gguf--tensor-types)) (elements 1))
    (unless spec (error "nl-llm-gguf: invalid tensor type %d for %s" type name))
    (dolist (dim dims)
      (when (> dim 9223372036854775807)
        (error "nl-llm-gguf: invalid tensor dimension for %s" name))
      (setq elements (* elements dim))
      (when (> elements 9223372036854775807)
        (error "nl-llm-gguf: tensor shape overflow for %s" name)))
    (unless (= (% (or (car dims) 1) (nth 1 spec)) 0)
      (error "nl-llm-gguf: tensor row is not block aligned for %s" name))
    (* (/ elements (nth 1 spec)) (nth 2 spec))))

(defun nl-llm-gguf-open (file &optional override-kv)
  "Open GGUF FILE without reading tensor data.
If OVERRIDE-KV is non-nil, parse and retain its `--override-kv' string."
  (let* ((size (file-attribute-size (file-attributes file)))
         (magic (nl-llm-gguf--read file 0 4)))
    (unless (equal magic "GGUF") (error "nl-llm-gguf: wrong magic in %s" file))
    (let* ((version (nl-llm-gguf--uint file 4 4)) (p 8) (nt (nl-llm-gguf--uint file p 8))
           (_ (setq p (+ p 8))) (nk (nl-llm-gguf--uint file p 8))
           (meta (make-hash-table :test 'equal))
           (meta-types (make-hash-table :test 'equal))
           (meta-raw (make-hash-table :test 'equal))
           (meta-order nil) (tensors (make-hash-table :test 'equal))
           (tensor-names nil))
      (unless (memq version '(2 3)) (error "nl-llm-gguf: unsupported version %d" version))
      (when (or (> nt 1000000) (> nk 1000000)) (error "nl-llm-gguf: unreasonable header count"))
      (setq p (+ p 8))
      (dotimes (_ nk)
        (let* ((kv-at p) (kv (nl-llm-gguf--str file p)) (key (car kv)) (q (cdr kv))
               (type (nl-llm-gguf--uint file q 4)) (v (nl-llm-gguf--value file (+ q 4) type)))
          (when (or (string-empty-p key) (string-search (string 0) key)
                    (gethash key meta))
            (error "nl-llm-gguf: empty, NUL-containing, or duplicate metadata key"))
          (puthash key (car v) meta)
          (puthash key type meta-types)
          (puthash key (nl-llm-gguf--read file kv-at ( - (cdr v) kv-at)) meta-raw)
          (push key meta-order)
          (setq p (cdr v))))
      (let* ((align (or (gethash "general.alignment" meta) 32)))
        (unless (and (integerp align) (> align 0) (= 0 (logand align (1- align))))
          (error "nl-llm-gguf: alignment is not a power of two"))
        (dotimes (_ nt)
          (let* ((name-pair (nl-llm-gguf--str file p)) (name (car name-pair)) (q (cdr name-pair))
                 (nd (nl-llm-gguf--uint file q 4)) (dims nil))
            (when (or (string-search (string 0) name)
                      (>= (length (encode-coding-string name 'utf-8 t)) 64)
                      (gethash name tensors) (> nd 4))
              (error "nl-llm-gguf: invalid tensor name or rank"))
            (setq q (+ q 4))
            (dotimes (_ nd) (push (nl-llm-gguf--uint file q 8) dims) (setq q (+ q 8)))
            (let* ((type (nl-llm-gguf--uint file q 4))
                   (off (nl-llm-gguf--uint file (+ q 4) 8))
                   (shape (nreverse dims))
                   (nbytes (nl-llm-gguf--tensor-bytes type shape name)))
              (puthash name (list :type type :dims (vconcat shape) :offset off
                                  :header-offset p :bytes nbytes :file file) tensors)
              (push name tensor-names)
              (setq p (+ q 12)))))
        (let* ((data-at (* align (/ (+ p align -1) align))))
          (when (> p size) (error "nl-llm-gguf: tensor header outside file"))
          (when (and (> nt 0) (> data-at size)) (error "nl-llm-gguf: tensor data section outside file"))
          (let ((expected 0))
            (dolist (name (reverse tensor-names))
              (let ((tensor (gethash name tensors)))
                (unless (= (plist-get tensor :offset) expected)
                         (error "nl-llm-gguf: tensor %s has offset %d, expected %d"
                                name (plist-get tensor :offset) expected))
                       (setq expected (+ expected
                                         (* align (/ (+ (plist-get tensor :bytes) align -1) align))))))
            (when (and (> nt 0) (> (+ data-at expected) size))
              (error "nl-llm-gguf: tensor data section outside file")))
          (nl-llm-gguf--make :file file :size size :version version :alignment align
                             :metadata meta :metadata-types meta-types :metadata-raw meta-raw
                             :metadata-order (nreverse meta-order)
                             :tensor-index tensors :tensor-order (nreverse tensor-names)
                             :data-at data-at
                             :overrides (if (stringp override-kv)
                                            (nl-llm-gguf-parse-overrides override-kv)
                                          override-kv)))))))

(defun nl-llm-gguf-keys (gguf)
  "Return metadata keys in GGUF."
  (nl-llm-gguf-metadata-order gguf))

(defun nl-llm-gguf-get (gguf key &optional expected-type)
  "Return metadata KEY from GGUF, decoding arrays when requested.
When GGUF was opened with overrides, return the first matching override.
If EXPECTED-TYPE is non-nil, it must be `int', `float', `bool', or `str' and
only an override with that tag applies, matching b13726 model lookups."
  (let* ((override (cl-find-if
                    (lambda (item) (equal (nl-llm-gguf-override-key item) key))
                    (nl-llm-gguf-overrides gguf)))
         (v (gethash key (nl-llm-gguf-metadata gguf))))
    (when (and override
               (or (null expected-type)
                   (eq expected-type (nl-llm-gguf-override-type override))))
      (setq v (nl-llm-gguf-override-value override)))
    (if (and (listp v) (eq (car v) :gguf-array))
        (let* ((type (nth 1 v)) (n (nth 2 v)) (start (nth 3 v)) (p 0)
               (bytes (nl-llm-gguf--read (nl-llm-gguf-file gguf) start (- (nth 4 v) start)))
               (out (make-vector n nil)))
          (dotimes (i n) (let ((x (nl-llm-gguf--scalar-bytes bytes p type)))
                          (aset out i (car x)) (setq p (cdr x))))
          (puthash key out (nl-llm-gguf-metadata gguf)) out)
      v)))

(defun nl-llm-gguf-tensor (gguf name)
  "Return tensor descriptor for NAME in GGUF."
  (gethash name (nl-llm-gguf-tensors gguf)))

(defun nl-llm-gguf-tensors (gguf)
  "Return the tensor index for GGUF."
  (nl-llm-gguf-tensor-index gguf))

(defun nl-llm-gguf-tensor-string (gguf name &optional start bytes)
  "Read BYTES from tensor NAME beginning at START, as unibyte data."
  (let* ((tensor (or (nl-llm-gguf-tensor gguf name)
                     (error "nl-llm-gguf: unknown tensor %s" name)))
         (start (or start 0))
         (count (or bytes (- (plist-get tensor :bytes) start)))
         (at (+ (nl-llm-gguf-data-at gguf) (plist-get tensor :offset) start)))
    (unless (and (>= start 0) (>= count 0)
                 (<= (+ start count) (plist-get tensor :bytes)))
      (error "nl-llm-gguf: tensor range is outside %s" name))
    (nl-llm-gguf--read (nl-llm-gguf-file gguf) at count)))

(provide 'nl-llm-gguf)
;;; nl-llm-gguf.el ends here
