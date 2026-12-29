;;; gguf-lora-f32-test.el --- tiny Llama LoRA parity -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)
(load "gguf.el" nil t)

(let* ((root (getenv "GGUF_LORA_CASE_DIR"))
       (adapter (expand-file-name "lora-case" root))
       (base (expand-file-name "base" root))
       (reference (nl-llm-gguf-open (expand-file-name "reference.gguf" root)))
       (output (expand-file-name "actual.gguf" root)))
  (nl-llm-gguf-cli-lora-f32 adapter base output)
  (let ((actual (nl-llm-gguf-open output)))
    (unless (equal (nl-llm-gguf-keys reference) (nl-llm-gguf-keys actual))
      (error "GGUF LoRA metadata key/order mismatch"))
    (dolist (key (nl-llm-gguf-keys reference))
      (unless (equal (nl-llm-gguf-get reference key) (nl-llm-gguf-get actual key))
        (error "GGUF LoRA metadata value mismatch: %s" key)))
    (dolist (name '("blk.0.attn_q.weight.lora_a" "blk.0.attn_q.weight.lora_b"))
      (let ((expected (nl-llm-gguf-tensor reference name))
            (found (nl-llm-gguf-tensor actual name)))
        (unless (and expected found (equal (plist-get expected :dims) (plist-get found :dims))
                     (equal (nl-llm-gguf-tensor-string reference name)
                            (nl-llm-gguf-tensor-string actual name)))
          (error "GGUF LoRA tensor mismatch: %s" name)))))
  (princ "GGUF Llama F32 LoRA parity passed\n"))

;;; gguf-lora-f32-test.el ends here
