;;; convert-embedding-gemma-init-test.el --- EmbeddingGemma init parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_EMBEDDING_GEMMA_INIT_CASES")
                 "/tmp/convert-embedding-gemma-init-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((modules (if (nl-llm-convert--python-truthy-p
                        (gethash "modules_present" case))
                        (gethash "modules" case) nil))
           (actual
            (condition-case err
                (nl-llm-convert-embedding-gemma-init-dense
                 (gethash "enabled" case) modules
                 (gethash "model_files" case)
                 (gethash "module_configs" case))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "EmbeddingGemma init case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((dimensions
               (mapcar (lambda (entry) (cons (car entry) (cdr entry)))
                       (plist-get actual :dense-features-dims))))
          (unless (and (equal (plist-get actual :module-paths)
                              (gethash "module_paths" expected))
                       (equal dimensions (gethash "dense_dimensions" expected)))
            (error "EmbeddingGemma init case %s expected %S / %S, got %S"
                   (gethash "label" case) (gethash "module_paths" expected)
                   (gethash "dense_dimensions" expected) actual))))
      (setq count (1+ count))))
  (princ (format "EmbeddingGemma init parity: %d cases passed\n" count)))

;;; convert-embedding-gemma-init-test.el ends here
