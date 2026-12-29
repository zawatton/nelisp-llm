;;; safetensors-test.el --- header and shard tests -*- lexical-binding: t; -*-
(require 'nl-llm-gguf)
(let* ((root "/tmp/gguf-safetensors")
       (file (expand-file-name "model-00001-of-00002.safetensors" root))
       (single (nl-llm-gguf-safetensors-open file))
       (tensor (nl-llm-gguf-safetensors-tensor single "first.weight"))
       (index (nl-llm-gguf-safetensors-index-open
               (expand-file-name "model.safetensors.index.json" root))))
  (unless (and (equal (nl-llm-gguf-safetensors-keys single) '("first.weight"))
               (equal (plist-get tensor :dtype) "U8")
               (equal (plist-get tensor :shape) [4])
               (equal (nl-llm-gguf-safetensors-string single "first.weight")
                      (unibyte-string 0 1 127 255))
               (equal (nl-llm-gguf-safetensors-index-string index "second.weight")
                      (unibyte-string 0 56 0 188)))
    (error "safetensors header or sharded lookup mismatch"))
  (unless (condition-case nil
              (progn (nl-llm-gguf-safetensors-string single "first.weight" 3 2) nil)
            (error t))
    (error "safetensors out-of-range read was accepted"))
  (let* ((cases-dir (getenv "SAFETENSORS_CASE_DIR"))
         (expected (with-temp-buffer
                     (insert-file-contents
                      (expand-file-name "reference.json" cases-dir))
                     (json-parse-buffer :object-type 'hash-table :array-type 'list))))
    (dolist (case (gethash "cases" expected))
      (let* ((name (gethash "name" case))
             (reference (gethash "accepted" case))
             (accepted (condition-case nil
                           (progn
                             (nl-llm-gguf-safetensors-open
                              (expand-file-name (concat name ".safetensors") cases-dir))
                             t)
                         (error nil))))
        (unless (eq (if accepted t :false) reference)
          (error "safetensors reference mismatch: %s expected %S got %S"
                 name reference accepted)))))
  (princ "safetensors headers, ranges, shards, and reference validation passed\n"))
