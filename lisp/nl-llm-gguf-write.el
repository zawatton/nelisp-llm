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

(defun nl-llm-gguf-write--header-records (version alignment fields tensors)
  "Build GGUF header VERSION with raw metadata FIELDS and TENSORS."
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
    (setq header (concat header
                         (nl-llm-gguf-write--padding
                          (mod (- alignment (mod (length header) alignment)) alignment))))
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

(defun nl-llm-gguf-write-records (path version alignment fields tensors)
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
                                      version alignment fields ordered))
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
