;;; nl-llm-convert-spm.el --- SentencePiece conversion data -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
;; Source of truth: llama.cpp tag b13726, TextModel._create_vocab_sentencepiece.

;;; Code:

(require 'cl-lib)
(require 'json)
(require 'nl-llm-convert-vocab)

(defun nl-llm-convert-spm--varint (data pos limit)
  "Read a protobuf varint in DATA at POS, bounded by LIMIT.
Return (VALUE . NEXT-POS)."
  (let ((value 0) (shift 0) byte)
    (catch 'done
      (while (and (< pos limit) (< shift 70))
        (setq byte (aref data pos)
              pos (1+ pos)
              value (logior value (ash (logand byte #x7f) shift)))
        (if (= 0 (logand byte #x80))
            (throw 'done (cons value pos))
          (setq shift (+ shift 7))))
      (error "invalid or truncated SentencePiece protobuf varint"))))

(defun nl-llm-convert-spm--skip-field (data pos wire limit)
  "Skip a protobuf WIRE value in DATA from POS, bounded by LIMIT."
  (pcase wire
    (0 (cdr (nl-llm-convert-spm--varint data pos limit)))
    (1 (let ((end (+ pos 8)))
         (when (> end limit) (error "truncated SentencePiece fixed64"))
         end))
    (2 (let* ((length-pos (nl-llm-convert-spm--varint data pos limit))
              (end (+ (cdr length-pos) (car length-pos))))
         (when (> end limit) (error "truncated SentencePiece bytes field"))
         end))
    (5 (let ((end (+ pos 4)))
         (when (> end limit) (error "truncated SentencePiece fixed32"))
         end))
    (_ (error "unsupported SentencePiece protobuf wire type %d" wire))))

(defun nl-llm-convert-spm--u32 (data pos limit)
  "Read little-endian uint32 from DATA at POS, bounded by LIMIT."
  (when (> (+ pos 4) limit) (error "truncated SentencePiece float"))
  (+ (aref data pos)
     (ash (aref data (+ pos 1)) 8)
     (ash (aref data (+ pos 2)) 16)
     (ash (aref data (+ pos 3)) 24)))

(defun nl-llm-convert-spm--float32 (bits)
  "Decode IEEE-754 binary32 BITS into a Lisp float."
  (let* ((sign (if (/= 0 (logand bits #x80000000)) -1.0 1.0))
         (exponent (logand (ash bits -23) #xff))
         (mantissa (logand bits #x7fffff)))
    (cond ((= exponent 255) (if (= mantissa 0)
                                (* sign 1.0e+INF)
                              0.0e+NaN))
          ((= exponent 0)
           (* sign (/ mantissa 8388608.0) (expt 2.0 -126)))
          (t (* sign (+ 1.0 (/ mantissa 8388608.0))
                (expt 2.0 (- exponent 127)))))))

(defun nl-llm-convert-spm--piece (data start limit)
  "Read a SentencePiece piece message in DATA from START to LIMIT."
  (let ((pos start) (text "") (score 0.0) (type 1))
    (while (< pos limit)
      (let* ((tag-pos (nl-llm-convert-spm--varint data pos limit))
             (tag (car tag-pos))
             (field (ash tag -3))
             (wire (logand tag 7)))
        (setq pos (cdr tag-pos))
        (pcase field
          (1 (unless (= wire 2) (error "invalid SentencePiece text wire type"))
             (let* ((length-pos (nl-llm-convert-spm--varint data pos limit))
                    (size (car length-pos))
                    (begin (cdr length-pos))
                    (end (+ begin size)))
               (when (> end limit) (error "truncated SentencePiece text"))
               (setq text (decode-coding-string (substring data begin end)
                                                'utf-8-unix t)
                     pos end)))
          (2 (unless (= wire 5) (error "invalid SentencePiece score wire type"))
             (setq score (nl-llm-convert-spm--float32
                          (nl-llm-convert-spm--u32 data pos limit))
                   pos (+ pos 4)))
          (3 (unless (= wire 0) (error "invalid SentencePiece type wire type"))
             (let ((value (nl-llm-convert-spm--varint data pos limit)))
               (setq type (car value) pos (cdr value))))
          (_ (setq pos (nl-llm-convert-spm--skip-field data pos wire limit))))))
    (list text score type)))

(defun nl-llm-convert-spm-read-model (file)
  "Read b13726 SentencePiece ModelProto FILE.
Return a plist with :tokens, :scores, and :types vectors."
  (let* ((data (with-temp-buffer
                 (set-buffer-multibyte nil)
                 (insert-file-contents-literally file)
                 (buffer-string)))
         (limit (length data))
         (pos 0) (tokens nil) (scores nil) (types nil))
    (while (< pos limit)
      (let* ((tag-pos (nl-llm-convert-spm--varint data pos limit))
             (tag (car tag-pos))
             (field (ash tag -3))
             (wire (logand tag 7)))
        (setq pos (cdr tag-pos))
        (if (and (= field 1) (= wire 2))
            (let* ((length-pos (nl-llm-convert-spm--varint data pos limit))
                   (size (car length-pos))
                   (begin (cdr length-pos))
                   (end (+ begin size)))
              (when (> end limit) (error "truncated SentencePiece piece"))
              (let ((piece (nl-llm-convert-spm--piece data begin end)))
                (push (nth 0 piece) tokens)
                (push (nth 1 piece) scores)
                (push (nth 2 piece) types))
              (setq pos end))
          (setq pos (nl-llm-convert-spm--skip-field data pos wire limit)))))
    (list :tokens (vconcat (nreverse tokens))
          :scores (vconcat (nreverse scores))
          :types (vconcat (nreverse types)))))

(defun nl-llm-convert-spm--json-file (file)
  "Read FILE as a JSON hash table, or return nil when it is absent."
  (when (file-exists-p file)
    (with-temp-buffer
      (insert-file-contents file)
      (json-parse-buffer :object-type 'hash-table :array-type 'list
                         :false-object :false :null-object nil))))

(defun nl-llm-convert-spm--python-index (id size)
  "Return Python list index for ID into SIZE, or nil when it is out of range."
  (when (< id size)
    (let ((index (if (< id 0) (+ size id) id)))
      (when (< index 0) (error "list assignment index out of range"))
      index)))

(defun nl-llm-convert-spm-create-vocab (path &optional vocab-size)
  "Apply b13726 TextModel._create_vocab_sentencepiece to PATH.
PATH is the model directory or tokenizer.model file.  VOCAB-SIZE overrides the
model's piece count.  Return :tokens, :scores, and :types vectors, padding any
additional slots with the reference values."
  (let* ((model-file (if (file-directory-p path)
                         (expand-file-name "tokenizer.model" path)
                       path))
         (directory (file-name-directory model-file))
         (model (nl-llm-convert-spm-read-model model-file))
         (pieces (plist-get model :tokens))
         (piece-scores (plist-get model :scores))
         (piece-types (plist-get model :types))
         (size (if (and vocab-size (> vocab-size 0)) vocab-size (length pieces)))
         (tokens (make-vector size nil))
         (scores (make-vector size -10000.0))
         (types (make-vector size 5))
         (added-file (nl-llm-convert-spm--json-file
                      (expand-file-name "added_tokens.json" directory)))
         (config (nl-llm-convert-spm--json-file
                  (expand-file-name "tokenizer_config.json" directory)))
         (decoder (and config (gethash "added_tokens_decoder" config))))
    (dotimes (id size)
      (aset tokens id (format "[PAD%d]" id)))
    (dotimes (id (min size (length pieces)))
      (aset tokens id (aref pieces id))
      (aset scores id (aref piece-scores id))
      (aset types id (aref piece-types id)))
    (when (hash-table-p added-file)
      (maphash
       (lambda (token id)
         (let ((index (nl-llm-convert-spm--python-index id size)))
           (when index
             (aset tokens index token)
             (aset scores index -1000.0)
             (aset types index 4))))
       added-file))
    (when (hash-table-p decoder)
      (maphash
       (lambda (id-text token-data)
         (let* ((id (string-to-number id-text))
                (index (nl-llm-convert-spm--python-index id size))
                (token (gethash "content" token-data))
                (special (gethash "special" token-data)))
           (when index
             (unless (stringp token)
               (error "added token decoder entry %s lacks content" id-text))
             (if (or (memq special '(t :true))
                     (nl-llm-convert-token-look-special-p token))
                 (aset types index 3)
               (setq token (replace-regexp-in-string "▁" " " token t t))
               (aset types index 4))
             (aset scores index -1000.0)
             (aset tokens index token))))
       decoder))
    (list :tokens tokens :scores scores :types types)))

(defun nl-llm-convert-spm-gguf-fields (path &optional vocab-size)
  "Return GGUF metadata records for b13726's SentencePiece vocab writer.
PATH is a model directory or tokenizer.model file.  Records use GGUF value
types and can be passed to nl-llm-gguf-write-new."
  (let ((data (nl-llm-convert-spm-create-vocab path vocab-size)))
    (list
     (list "general.architecture" 8 "llama")
     (list "tokenizer.ggml.model" 8 "llama")
     (list "tokenizer.ggml.pre" 8 "default")
     (list "tokenizer.ggml.tokens" 9
           (cons 8 (append (plist-get data :tokens) nil)))
     (list "tokenizer.ggml.scores" 9
           (cons 6 (append (plist-get data :scores) nil)))
     (list "tokenizer.ggml.token_type" 9
           (cons 5 (append (plist-get data :types) nil))))))

(provide 'nl-llm-convert-spm)
;;; nl-llm-convert-spm.el ends here
