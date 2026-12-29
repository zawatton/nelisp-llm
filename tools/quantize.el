;;; quantize.el --- GGUF quantization option helpers -*- lexical-binding: t; -*-

;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors

;;; Code:

(require 'cl-lib)
(require 'nl-llm-ggml-types)

(defun nl-llm-quantize-parse-ggml-type (text)
  "Return the GGML type symbol named by TEXT, case-insensitively.
Signal an error for a name absent from the b13726 type table."
  (unless (stringp text) (error "GGML type name must be a string"))
  (let ((name (downcase text)))
    (or (cl-loop for entry in nl-llm-ggml--type-table
                 when (string= name (downcase (symbol-name (car entry))))
                 return (car entry))
        (error "Invalid ggml_type %S" text))))

(defun nl-llm-quantize-parse-target-type (text)
  "Parse a --target-exclude GGML type name or enum ordinal TEXT."
  (unless (stringp text) (error "GGML type must be a string"))
  (or (condition-case nil
          (nl-llm-quantize-parse-ggml-type text)
        (error nil))
      (when (string-match-p "\\`[0-9]+\\'" text)
        (let* ((type (string-to-number text))
               (name (cdr (assq type nl-llm-ggml--enum-names))))
          (and name name)))
      (error "Invalid quant type %S" text)))

(defun nl-llm-quantize-parse-tensor-type (text)
  "Parse TEXT from --tensor-type as (lowercase-regex . GGML-TYPE)."
  (unless (stringp text) (error "Tensor type option must be a string"))
  (let ((separator (string-match "=" text)))
    (unless separator (error "Malformed tensor type %S" text))
    (when (= separator 0) (error "Missing tensor name in %S" text))
    (when (= separator (1- (length text)))
      (error "Missing quantization type in %S" text))
    (cons (downcase (substring text 0 separator))
          (nl-llm-quantize-parse-ggml-type (substring text (1+ separator))))))

(defun nl-llm-quantize-parse-tensor-type-file (file)
  "Read FILE as whitespace-separated --tensor-type assignments."
  (with-temp-buffer
    (insert-file-contents file)
    (let ((tokens (split-string (buffer-string) "[ \t\r\n]+" t))
          (result nil))
      (dolist (token tokens (nreverse result))
        (push (nl-llm-quantize-parse-tensor-type token) result)))))

(defun nl-llm-quantize-tensor-type-override (tensor-name overrides)
  "Return the first override type matching TENSOR-NAME, or nil.
OVERRIDES is the ordered list returned by the parse functions above."
  (unless (stringp tensor-name) (error "Tensor name must be a string"))
  (let ((name (downcase tensor-name)))
    (cl-loop for (pattern . type) in overrides
             when (string-match-p pattern name)
             return type)))

(defun nl-llm-quantize-parse-target-scoring (text)
  "Normalize b13726 --target-scoring TEXT to auto, estimated, or measured."
  (let ((value (downcase text)))
    (if (member value '("auto" "estimated" "measured"))
        value
      (error "Invalid scoring %S for --target-scoring" text))))

(provide 'nl-llm-quantize-options)

;;; quantize.el ends here
