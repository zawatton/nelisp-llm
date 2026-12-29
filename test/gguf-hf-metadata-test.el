;;; gguf-hf-metadata-test.el --- HF GGUF metadata parity -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)
(load "gguf.el" nil t)

(defun gguf-hf-test-equal (left right)
  "Compare decoded scalar or vector LEFT and RIGHT without numeric tolerance."
  (if (and (vectorp left) (vectorp right) (= (length left) (length right)))
      (let ((index 0) (same t))
        (while (and same (< index (length left)))
          (let ((a (aref left index)) (b (aref right index)))
            (setq same (if (and (numberp a) (numberp b)) (= a b) (equal a b))))
          (setq index (1+ index)))
        same)
    (if (and (numberp left) (numberp right)) (= left right) (equal left right))))

(let ((root (getenv "GGUF_HF_CASE_DIR")))
  (dolist (family '("llama" "llama-derived-rope-dim" "llama-experts" "llama-experts-softmax" "llama-experts-sqrtsoftplus" "llama-no-rope" "llama-no-rope-index" "llama-no-rope-index-float" "llama-no-rope-mask" "llama-no-rope-mixed" "llama-bidirectional" "llama-yarn" "llama-yarn-nested"
                   "llama-linear" "llama-longrope" "llama-norms"
                   "llama-special-flags" "llama-special-flags-nonbool" "llama-special-ids"
                   "llama-added-token-collision"
                   "llama-added-special-true" "llama-added-special-false"
                   "llama-added-special-null" "llama-added-special-zero"
                   "llama-added-special-one" "llama-added-special-empty-string"
                   "llama-added-special-empty-array" "llama-added-special-empty-object"
                   "llama-added-special-array" "llama-added-special-object"
                   "llama-added-normalized-spaces"
                   "llama-added-normalized-spaces-normalized"
                   "llama-added-normalized-underscores" "llama-added-normalized-fullwidth"
                   "llama-template-list" "llama-template-string" "llama-jinja" "llama-json-template"
                   "llama-prefix-space-true" "llama-prefix-space-false"
                   "llama-prefix-space-null" "llama-prefix-space-zero" "llama-prefix-space-empty-array"
                   "llama-rope-aliases"
                   "mistral" "qwen2" "qwen2-pooling" "qwen2-pooling-null-path"
                   "qwen3" "qwen3-classifier-null" "qwen3-embedding-config"
                   "qwen3-embedding-null" "qwen3-pooling-mode" "gemma" "gemma2" "gemma3"
                   "gemma3-defaults" "gemma3-rope-default"
                   "gemma3-window-missing-pattern" "gemma3-window-pattern-one"
                   "gemma3n" "gemma3n-unknown-wide-scalar"
                   "gemma3n-unknown-wide-vector" "gemma3n-config-defaults"
                   "gemma3n-invalid-pattern-fallback"
                   "qwen3-mrope" "qwen3-mrope-empty"))
    (let* ((directory (expand-file-name family root))
           (reference (nl-llm-gguf-open (expand-file-name (concat family ".reference.gguf") root)))
           (output (expand-file-name (concat family ".actual.gguf") root)))
      (nl-llm-gguf-cli-hf-metadata directory output "Test")
      (let ((actual (nl-llm-gguf-open output)))
        (unless (equal (nl-llm-gguf-keys reference) (nl-llm-gguf-keys actual))
          (error "GGUF HF metadata key/order mismatch: %s" family))
        (dolist (key (nl-llm-gguf-keys reference))
          (unless (gguf-hf-test-equal (nl-llm-gguf-get reference key)
                                      (nl-llm-gguf-get actual key))
            (error "GGUF HF metadata value mismatch: %s %s" family key))))))
  (let* ((expected (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "qwen2-bpe-unknown.reference.json" root))
                     (goto-char (point-min))
                     (json-parse-buffer :object-type 'hash-table)))
         (error-text (condition-case error-data
                       (progn (nl-llm-gguf-cli-hf-metadata
                               (expand-file-name "qwen2-bpe-unknown" root)
                               (expand-file-name "qwen2-bpe-unknown.actual.gguf" root) "Test")
                              nil)
                     (error (error-message-string error-data)))))
    (unless (and (eq :false (gethash "accepted" expected))
                 (equal error-text (gethash "error" expected)))
      (error "Qwen2 random BPE error differs from b13726: %S" error-text)))
  (let* ((expected (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "qwen2-pooling-missing-path.reference.json" root))
                     (goto-char (point-min))
                     (json-parse-buffer :object-type 'hash-table)))
         (accepted (condition-case nil
                       (progn (nl-llm-gguf-cli-hf-metadata
                               (expand-file-name "qwen2-pooling-missing-path" root)
                               (expand-file-name "qwen2-pooling-missing-path.actual.gguf" root)
                               "Test") t)
                     (error nil))))
    (unless (eq (if accepted t :false) (gethash "accepted" expected))
      (error "Qwen2 pooling missing-path acceptance differs from b13726")))
  (dolist (kind '("false" "zero" "empty-string" "empty-array" "empty-object"))
    (let* ((case-name (concat "qwen2-pooling-path-" kind))
           (expected (with-temp-buffer
                       (insert-file-contents
                        (expand-file-name (concat case-name ".reference.json") root))
                       (goto-char (point-min))
                       (json-parse-buffer :object-type 'hash-table)))
           (accepted (condition-case nil
                         (progn (nl-llm-gguf-cli-hf-metadata
                                 (expand-file-name case-name root)
                                 (expand-file-name (concat case-name ".actual.gguf") root)
                                 "Test") t)
                       (error nil))))
      (unless (eq (if accepted t :false) (gethash "accepted" expected))
        (error "Qwen2 pooling %s path acceptance differs from b13726" kind))))
  (let* ((expected (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "qwen3-embedding-empty-array.reference.json" root))
                     (goto-char (point-min))
                     (json-parse-buffer :object-type 'hash-table)))
         (accepted (condition-case nil
                       (progn (nl-llm-gguf-cli-hf-metadata
                               (expand-file-name "qwen3-embedding-empty-array" root)
                               (expand-file-name "qwen3-embedding-empty-array.actual.gguf" root)
                               "Test") t)
                     (error nil))))
    (unless (eq (if accepted t :false) (gethash "accepted" expected))
      (error "Qwen3 empty embedding pooling acceptance differs from b13726")))
  (princ "GGUF HF metadata parity passed for 7 families and generated config variants\n"))

;;; gguf-hf-metadata-test.el ends here
