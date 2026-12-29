;;; gguf-lora-f32-test.el --- tiny Llama LoRA projection parity -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)
(load "gguf.el" nil t)

(defun gguf-lora-test-file-bytes (file)
  "Read FILE as a byte string."
  (with-temp-buffer
    (set-buffer-multibyte nil)
    (insert-file-contents-literally file)
    (buffer-string)))

(let* ((root (getenv "GGUF_LORA_CASE_DIR"))
       (base (expand-file-name "base" root)))
  (dolist (item '(("q" "attn_q") ("k" "attn_k") ("v" "attn_v")
                  ("o" "attn_output") ("gate" "ffn_gate")
                  ("up" "ffn_up") ("down" "ffn_down")))
   (dolist (output-type '(f32 f16))
    (let* ((projection (car item))
           (adapter (expand-file-name (concat "lora-" projection) root))
           (reference (nl-llm-gguf-open
                       (expand-file-name
                        (format "reference-%s-%s.gguf" projection output-type) root)))
           (output (expand-file-name (format "actual-%s-%s.gguf" projection output-type) root))
           (target (cadr item))
           (prefix (concat "blk.0." target ".weight.lora_")))
      (nl-llm-gguf-cli-lora-write adapter base output output-type)
      (let ((actual (nl-llm-gguf-open output)))
        (unless (equal (nl-llm-gguf-keys reference) (nl-llm-gguf-keys actual))
          (error "GGUF LoRA metadata key/order mismatch: %s" projection))
        (dolist (key (nl-llm-gguf-keys reference))
          (unless (equal (nl-llm-gguf-get reference key) (nl-llm-gguf-get actual key))
            (error "GGUF LoRA metadata value mismatch: %s %s" projection key)))
        (dolist (suffix '("a" "b"))
          (let* ((name (concat prefix suffix))
                 (expected (nl-llm-gguf-tensor reference name))
                 (found (nl-llm-gguf-tensor actual name)))
            (unless (and expected found
                         (= (plist-get expected :type) (plist-get found :type))
                         (equal (plist-get expected :dims) (plist-get found :dims))
                         (equal (nl-llm-gguf-tensor-string reference name)
                                (nl-llm-gguf-tensor-string actual name)))
              (error "GGUF LoRA tensor mismatch: %s %s" output-type name)))))
    (unless (equal (gguf-lora-test-file-bytes
                    (expand-file-name (format "reference-%s-%s.gguf" projection output-type) root))
                   (gguf-lora-test-file-bytes output))
      (error "GGUF LoRA file bytes differ: %s %s" projection output-type)))
   ))
  (dolist (output-type '(f32 f16))
    (let* ((adapter (expand-file-name "lora-half" root))
           (reference (expand-file-name (format "reference-half-%s.gguf" output-type) root))
           (output (expand-file-name (format "actual-half-%s.gguf" output-type) root)))
      (nl-llm-gguf-cli-lora-write adapter base output output-type)
      (unless (equal (gguf-lora-test-file-bytes reference)
                     (gguf-lora-test-file-bytes output))
        (error "F16 input LoRA output differs: %s" output-type))))
  (dolist (projection '("q" "k"))
    (dolist (output-type '(f32 f16))
      (let* ((adapter (expand-file-name (concat "mistral-" projection) root))
             (base (expand-file-name "base-mistral" root))
             (reference (expand-file-name
                         (format "reference-mistral-%s-%s.gguf" projection output-type) root))
             (output (expand-file-name
                      (format "actual-mistral-%s-%s.gguf" projection output-type) root)))
        (nl-llm-gguf-cli-lora-write adapter base output output-type)
        (unless (equal (gguf-lora-test-file-bytes reference)
                       (gguf-lora-test-file-bytes output))
          (error "Mistral LoRA output differs: %s %s" projection output-type)))))
  (princ "GGUF Llama LoRA attention/MLP F32/F16 parity passed\n"))

;;; gguf-lora-f32-test.el ends here
