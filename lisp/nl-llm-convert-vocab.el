;;; nl-llm-convert-vocab.el --- HF vocabulary conversion helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

;;; Code:

(require 'cl-lib)

(cl-defstruct (nl-llm-convert-special-vocab
               (:constructor nl-llm-convert-special-vocab-create (&optional n-vocab)))
  "Mutable special-token subset used while loading tokenizer metadata."
  n-vocab special-token-ids normalizer-nfc normalizer-lowercase
  normalizer-strip-accents metaspace-prepend-scheme)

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
