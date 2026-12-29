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
  (dolist (dtype '("e4m3" "e5m2"))
    (dolist (output-type '(f32 f16 bf16 q8_0))
      (let* ((adapter (expand-file-name
                       (format "adapter-bin-%s-zip"
                               (if (equal dtype "e4m3") "four" "five")) root))
             (reference (expand-file-name
                         (format "reference-bin-%s-zip-%s.gguf" dtype output-type) root))
             (output (expand-file-name
                      (format "actual-bin-%s-zip-%s.gguf" dtype output-type) root)))
        (nl-llm-gguf-cli-lora-write adapter (expand-file-name "base" root)
                                    output output-type)
        (unless (equal (gguf-lora-f8-test-bytes reference)
                       (gguf-lora-f8-test-bytes output))
          (error "Float8 %s ZIP .bin LoRA output differs for %s" dtype output-type))))
    (let ((adapter (expand-file-name
                    (format "adapter-bin-%s-legacy"
                            (if (equal dtype "e4m3") "four" "five")) root))
          (reference (expand-file-name
                      (format "reference-bin-%s-legacy.rejected" dtype) root)))
      (unless (file-exists-p reference)
        (error "Reference did not record legacy Float8 rejection for %s" dtype))
      (unless (condition-case nil
                  (progn (nl-llm-gguf-cli-lora-write
                          adapter (expand-file-name "base" root)
                          (expand-file-name "unexpected.gguf" root) 'f32)
                         nil)
                (error t))
        (error "Legacy Float8 .bin input was accepted for %s" dtype)))
    )
  (dolist (dtype '("e4m3fnuz" "e5m2fnuz"))
    (let ((adapter (expand-file-name
                    (format "adapter-bin-%s-fnuz-zip"
                            (if (equal dtype "e4m3fnuz") "four" "five")) root)))
      (dolist (output-type '(f32 f16 bf16 q8_0))
        (let* ((reference (expand-file-name
                           (format "reference-bin-%s-zip-%s.gguf" dtype output-type) root))
               (output (expand-file-name
                        (format "actual-bin-%s-zip-%s.gguf" dtype output-type) root)))
          (nl-llm-gguf-cli-lora-write adapter (expand-file-name "base" root)
                                      output output-type)
          (unless (equal (gguf-lora-f8-test-bytes reference)
                         (gguf-lora-f8-test-bytes output))
            (error "Float8 %s ZIP .bin LoRA output differs for %s" dtype output-type)))))
    (let ((adapter (expand-file-name
                    (format "adapter-bin-%s-fnuz-legacy"
                            (if (equal dtype "e4m3fnuz") "four" "five")) root))
          (reference (expand-file-name
                      (format "reference-bin-%s-legacy.rejected" dtype) root)))
      (unless (file-exists-p reference)
        (error "Reference did not record legacy Float8 rejection for %s" dtype))
      (unless (condition-case nil
                  (progn (nl-llm-gguf-cli-lora-write
                          adapter (expand-file-name "base" root)
                          (expand-file-name "unexpected-fnuz.gguf" root) 'f32)
                         nil)
                (error t))
        (error "Legacy Float8 .bin input was accepted for %s" dtype))))
  (princ "Float8 E4M3/E5M2/FNUZ LoRA parity passed for all 256 bit patterns\n"))
