;;; gguf-lora-f8-test.el --- Float8 LoRA reference parity -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)
(load "gguf.el" nil t)

(defun gguf-lora-f8-test-bytes (file)
  "Read FILE as bytes for an exact comparison."
  (with-temp-buffer
    (set-buffer-multibyte nil)
    (insert-file-contents-literally file)
    (buffer-string)))

(let ((root (getenv "GGUF_LORA_F8_CASE_DIR")))
  (dolist (dtype '("e4m3" "e5m2"))
    (dolist (output-type '(f32 f16 bf16 q8_0))
      (let* ((adapter (expand-file-name (if (equal dtype "e4m3") "adapter-four"
                                          "adapter-five") root))
             (reference (expand-file-name
                         (format "reference-%s-%s.gguf" dtype output-type) root))
             (output (expand-file-name
                      (format "actual-%s-%s.gguf" dtype output-type) root)))
        (nl-llm-gguf-cli-lora-write adapter (expand-file-name "base" root)
                                    output output-type)
        (unless (equal (gguf-lora-f8-test-bytes reference)
                       (gguf-lora-f8-test-bytes output))
          (error "Float8 %s LoRA output differs for %s" dtype output-type)))))
  (princ "Float8 E4M3/E5M2 LoRA parity passed for all 256 bit patterns\n"))
