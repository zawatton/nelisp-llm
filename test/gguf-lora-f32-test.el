;;; gguf-lora-f32-test.el --- tiny Llama LoRA projection parity -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)
(load "gguf.el" nil t)

(let* ((root (getenv "GGUF_LORA_CASE_DIR"))
       (base (expand-file-name "base" root)))
  (dolist (projection '("q" "k" "v" "o"))
    (let* ((adapter (expand-file-name (concat "lora-" projection) root))
           (reference (nl-llm-gguf-open
                       (expand-file-name (concat "reference-" projection ".gguf") root)))
           (output (expand-file-name (concat "actual-" projection ".gguf") root))
           (target (if (equal projection "o") "attn_output" (concat "attn_" projection)))
           (prefix (concat "blk.0." target ".weight.lora_")))
      (nl-llm-gguf-cli-lora-f32 adapter base output)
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
            (unless (and expected found (equal (plist-get expected :dims) (plist-get found :dims))
                         (equal (nl-llm-gguf-tensor-string reference name)
                                (nl-llm-gguf-tensor-string actual name)))
              (error "GGUF LoRA tensor mismatch: %s" name)))))))
  (princ "GGUF Llama F32 LoRA q/k/v/o parity passed\n"))

;;; gguf-lora-f32-test.el ends here
