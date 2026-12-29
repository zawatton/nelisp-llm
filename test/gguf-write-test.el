;;; gguf-write-test.el --- GGUF round-trip write tests -*- lexical-binding: t; -*-

(require 'nl-llm-gguf)
(require 'nl-llm-gguf-write)

(let ((dir (file-name-directory (or load-file-name buffer-file-name))))
  (dolist (name '("gguf-metadata.gguf" "gguf-tensors.gguf"))
    (let* ((source (expand-file-name (concat "fixtures/" name) dir))
           (destination (make-temp-file "gguf-roundtrip-"))
           (gguf (nl-llm-gguf-open source))
           (size (file-attribute-size (file-attributes source))))
      (unwind-protect
          (progn
            (nl-llm-gguf-write gguf destination)
            (unless (= (file-attribute-size (file-attributes destination)) size)
              (error "GGUF round-trip changed file size for %s" name))
            (unless (equal (nl-llm-gguf--read source 0 size)
                           (nl-llm-gguf--read destination 0 size))
              (error "GGUF round-trip changed bytes for %s" name)))
        (when (file-exists-p destination) (delete-file destination))))))

(princ "GGUF reference files round-trip byte-identically\n")
;;; gguf-write-test.el ends here
