;;; nl-llm-gguf-write.el --- write GGUF containers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)
(require 'nl-llm-gguf)
(require 'subr-x)

(declare-function nl-llm-gguf-tensor-order "nl-llm-gguf" (gguf))

(defun nl-llm-gguf-write--uint (value bytes)
  "Encode unsigned VALUE in BYTES little-endian bytes."
  (let ((result (make-string bytes 0)) (value (mod value (ash 1 (* 8 bytes)))))
    (set-text-properties 0 bytes nil result)
    (dotimes (i bytes)
      (aset result i (logand value 255))
      (setq value (ash value -8)))
    (encode-coding-string result 'binary t)))

(defun nl-llm-gguf-write--string (value)
  "Encode VALUE as a GGUF string."
  (let ((bytes (encode-coding-string value 'utf-8 t)))
    (concat (nl-llm-gguf-write--uint (length bytes) 8) bytes)))

(defun nl-llm-gguf-write--round-shift (integer shift)
  "Round positive INTEGER divided by 2**SHIFT to nearest, ties to even."
  (if (<= shift 0)
      (ash integer (- shift))
    (let* ((quotient (ash integer (- shift)))
           (remainder (- integer (ash quotient shift)))
           (half (ash 1 (1- shift))))
      (if (or (> remainder half)
              (and (= remainder half) (= (logand quotient 1) 1)))
          (1+ quotient) quotient))))

(defun nl-llm-gguf-write--float-bits (value bits)
  "Return IEEE-754 encoding of VALUE at 32 or 64 BITS."
  (let* ((fraction-bits (if (= bits 32) 23 52))
         (exponent-bits (if (= bits 32) 8 11))
         (bias (if (= bits 32) 127 1023))
         (minimum-exponent (- 1 bias))
         (maximum-exponent bias)
         (sign (if (or (< value 0)
                       (and (zerop value)
                            (string-prefix-p "-" (format "%s" value))))
                   1 0))
         (absolute (abs (float value)))
         (exponent-max (1- (ash 1 exponent-bits))))
    (cond
     ((isnan absolute)
      (logior (ash sign (1- bits)) (ash exponent-max fraction-bits)
              (ash 1 (1- fraction-bits))))
     ((= absolute 1.0e+INF)
      (logior (ash sign (1- bits)) (ash exponent-max fraction-bits)))
     ((zerop absolute) (ash sign (1- bits)))
     (t
      (let* ((decomposed (frexp absolute))
             (mantissa (car decomposed))
             (binary-exponent (cdr decomposed))
             (actual-exponent (1- binary-exponent))
             (significand nil) (encoded-exponent nil) (fraction nil))
        (if (>= actual-exponent minimum-exponent)
            (progn
              (setq significand
                    (round (* mantissa (ash 1 (1+ fraction-bits)))))
              (when (>= significand (ash 1 (1+ fraction-bits)))
                (setq significand (ash significand -1)
                      actual-exponent (1+ actual-exponent)))
              (setq encoded-exponent (+ actual-exponent bias)
                    fraction (- significand (ash 1 fraction-bits)))
              (when (> actual-exponent maximum-exponent)
                (setq encoded-exponent exponent-max fraction 0)))
          (setq fraction
                (round (* mantissa
                          (expt 2 (+ binary-exponent fraction-bits bias -1))))
                encoded-exponent 0)
          (when (>= fraction (ash 1 fraction-bits))
            (setq encoded-exponent 1 fraction 0)))
        (logior (ash sign (1- bits)) (ash encoded-exponent fraction-bits) fraction))))))

(defun nl-llm-gguf-write--value (type value)
  "Encode metadata VALUE of GGUF TYPE (numeric GGUFValueType)."
  (if (= type 8)
      (nl-llm-gguf-write--string value)
    (let ((width (aref [1 1 2 2 4 4 4 1 8 0 8 8 8] type)))
      (if (= type 9)
          (let* ((subtype (car value)) (items (cdr value)))
            (concat (nl-llm-gguf-write--uint subtype 4)
                    (nl-llm-gguf-write--uint (length items) 8)
                    (mapconcat (lambda (item) (nl-llm-gguf-write--value subtype item)) items "")))
        (nl-llm-gguf-write--uint
         (cond ((= type 6) (nl-llm-gguf-write--float-bits value 32))
               ((= type 12) (nl-llm-gguf-write--float-bits value 64))
               ((= type 7) (if value 1 0))
               (t value)) width)))))

(defun nl-llm-gguf-write-field (key type value)
  "Encode metadata KEY, TYPE and VALUE as one GGUF record.
For arrays, VALUE is (ELEMENT-TYPE . ITEMS)."
  (concat (nl-llm-gguf-write--string key)
          (nl-llm-gguf-write--uint type 4)
          (nl-llm-gguf-write--value type value)))

(defun nl-llm-gguf-write-new (path metadata &optional tensors version alignment pad-header)
  "Write a new GGUF file at PATH from METADATA and TENSORS.
METADATA is a list of (KEY TYPE VALUE) records; array VALUE is
(ELEMENT-TYPE . ITEMS). TENSORS are plists with :name, :type, :dims and
:data as an unibyte string. VERSION defaults to 3 and ALIGNMENT to 32.
PAD-HEADER is passed to the low-level writer; `no-pad' omits header padding."
  (let ((fields nil)
        (field-tail nil)
        (field-index (make-hash-table :test 'equal))
        (records nil))
    (dolist (item metadata)
      (let* ((key (nth 0 item))
             (field (nl-llm-gguf-write-field key (nth 1 item) (nth 2 item)))
             (index (gethash key field-index 'missing)))
        (if (eq index 'missing)
            (let ((node (list field)))
              (if field-tail (setcdr field-tail node) (setq fields node))
              (setq field-tail node)
              (puthash key node field-index))
          (setcar index field))))
    (let ((source-at 0) (names (make-hash-table :test 'equal)))
      (dolist (item tensors)
        (let* ((name (plist-get item :name))
               (type (plist-get item :type))
               (dims (plist-get item :dims))
               (data (plist-get item :data))
               (shape (if (vectorp dims) (append dims nil) dims))
               (expected (and (stringp name) (integerp type) (listp shape)
                              (nl-llm-gguf--tensor-bytes type shape name))))
          (unless (and (stringp data) (not (multibyte-string-p data))
                       (not (gethash name names)) expected (= (length data) expected))
            (error "nl-llm-gguf: invalid new tensor record %s" name))
          (puthash name t names)
          (push (list :name name :type type :dims dims :bytes (length data)
                      :file path :source-at source-at :full-dims (plist-get item :full-dims)) records)
          (setq source-at (+ source-at (length data))))))
    (setq records (nreverse records))
    (if records
        (let ((temporary (make-temp-file (expand-file-name ".gguf-data-" (or (file-name-directory path) default-directory)))))
          (unwind-protect
              (progn
                (with-temp-buffer
                  (set-buffer-multibyte nil)
                  (dolist (item tensors) (insert (plist-get item :data)))
                  (let ((coding-system-for-write 'binary)) (write-region (point-min) (point-max) temporary nil 'silent)))
                (dolist (record records) (plist-put record :file temporary))
                (nl-llm-gguf-write-records path (or version 3) (or alignment 32) fields records pad-header))
            (when (file-exists-p temporary) (delete-file temporary))))
      (nl-llm-gguf-write-records path (or version 3) (or alignment 32) fields nil pad-header))))

(defun nl-llm-gguf-write-u16-field (key value)
  "Encode KEY and unsigned 16-bit VALUE as a raw GGUF metadata field."
  (concat (nl-llm-gguf-write--string key)
          (nl-llm-gguf-write--uint 2 4)
          (nl-llm-gguf-write--uint value 2)))

(defun nl-llm-gguf-write-i32-field (key value)
  "Encode KEY and signed 32-bit VALUE as a raw GGUF metadata field."
  (concat (nl-llm-gguf-write--string key)
          (nl-llm-gguf-write--uint 5 4)
          (nl-llm-gguf-write--uint value 4)))

(defun nl-llm-gguf-write--padding (length)
  "Return LENGTH zero bytes."
  (make-string length 0))

(defun nl-llm-gguf-write--header-records (version alignment fields tensors &optional pad-header)
  "Build GGUF header VERSION with raw metadata FIELDS and TENSORS.
PAD-HEADER requests normal data alignment padding."
  (let ((header (encode-coding-string "GGUF" 'binary t))
        (offset 0))
    (setq header (concat header (nl-llm-gguf-write--uint version 4)
                         (nl-llm-gguf-write--uint (length tensors) 8)
                         (nl-llm-gguf-write--uint (length fields) 8)))
    (dolist (field fields) (setq header (concat header field)))
    (dolist (tensor tensors)
      (let* ((name (plist-get tensor :name))
             (dims (plist-get tensor :dims))
             (rank (if (plist-get tensor :full-dims) 4 (length dims))))
        (setq header (concat header (nl-llm-gguf-write--string name)
                             (nl-llm-gguf-write--uint rank 4)))
        (dotimes (i rank)
          (setq header
                (concat header (nl-llm-gguf-write--uint
                                (if (< i (length dims)) (aref dims i) 1) 8))))
        (setq header (concat header
                             (nl-llm-gguf-write--uint (plist-get tensor :type) 4)
                             (nl-llm-gguf-write--uint offset 8)))
        (let ((bytes (plist-get tensor :bytes)))
          (setq offset (* alignment (/ (+ offset bytes alignment -1) alignment))))))
    (when pad-header
      (setq header (concat header
                           (nl-llm-gguf-write--padding
                            (mod (- alignment (mod (length header) alignment)) alignment)))))
    header))

(defun nl-llm-gguf-write--append (path bytes)
  "Append unibyte BYTES to PATH."
  (unless (string-empty-p bytes)
    (with-temp-buffer
      (set-buffer-multibyte nil)
      (insert bytes)
      (let ((coding-system-for-write 'binary))
        (write-region (point-min) (point-max) path 'append 'silent)))))

(defun nl-llm-gguf-write--copy-range (source destination start count)
  "Copy COUNT bytes from SOURCE at START to DESTINATION in bounded chunks."
  (let ((at start) (end (+ start count)))
    (while (< at end)
      (let ((next (min end (+ at (* 1024 1024)))))
        (nl-llm-gguf-write--append
         destination (nl-llm-gguf--read source at (- next at)))
        (setq at next)))))

(defun nl-llm-gguf-write-records (path version alignment fields tensors &optional pad-header)
  "Write a GGUF file at PATH from raw metadata FIELDS and TENSORS.
Each tensor plist has :name, :type, :dims, :bytes, :file, and :source-at."
  (let* ((directory (or (file-name-directory path) default-directory))
         (temporary (make-temp-file (expand-file-name ".gguf-write-" directory)))
         (offset 0) (ordered nil))
    (dolist (tensor tensors)
      (let ((record (copy-sequence tensor)))
        (setq record (plist-put record :offset offset))
        (push record ordered)
        (let ((bytes (plist-get record :bytes)))
          (setq offset (* alignment (/ (+ offset bytes alignment -1) alignment))))))
    (setq ordered (nreverse ordered))
    (unwind-protect
        (progn
          (nl-llm-gguf-write--append temporary
                                     (nl-llm-gguf-write--header-records
                                      version alignment fields ordered
                                      (not (eq pad-header 'no-pad))))
          (dolist (tensor ordered)
            (let ((source (plist-get tensor :file))
                  (source-at (plist-get tensor :source-at))
                  (bytes (plist-get tensor :bytes)))
              (nl-llm-gguf-write--copy-range source temporary source-at bytes)
              (let ((padded (* alignment (/ (+ bytes alignment -1) alignment))))
                (nl-llm-gguf-write--append temporary
                                          (nl-llm-gguf-write--padding (- padded bytes))))))
          (rename-file temporary path t))
      (when (file-exists-p temporary) (delete-file temporary)))))

(defun nl-llm-gguf-write--tensor-record (gguf name)
  "Return a copy-ready tensor record for NAME in GGUF."
  (let ((tensor (nl-llm-gguf-tensor gguf name)))
    (list :name name :type (plist-get tensor :type) :dims (plist-get tensor :dims)
          :bytes (plist-get tensor :bytes) :file (nl-llm-gguf-file gguf)
          :source-at (+ (nl-llm-gguf-data-at gguf) (plist-get tensor :offset)))))

(defun nl-llm-gguf-write (gguf path)
  "Write GGUF to PATH, preserving metadata and tensor payload bytes."
  (let ((names (nl-llm-gguf-tensor-order gguf)))
    (if (null names)
        (copy-file (nl-llm-gguf-file gguf) path t)
      (nl-llm-gguf-write-records
       path (nl-llm-gguf-version gguf) (nl-llm-gguf-alignment gguf)
       (mapcar (lambda (key) (gethash key (nl-llm-gguf-metadata-raw gguf)))
               (nl-llm-gguf-metadata-order gguf))
       (mapcar (lambda (name) (nl-llm-gguf-write--tensor-record gguf name)) names)))))

(provide 'nl-llm-gguf-write)
;;; nl-llm-gguf-write.el ends here
