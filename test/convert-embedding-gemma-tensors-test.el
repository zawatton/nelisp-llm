;;; convert-embedding-gemma-tensors-test.el --- EmbeddingGemma tensor parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_EMBEDDING_GEMMA_TENSORS_CASES")
                 "/tmp/convert-embedding-gemma-tensors-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (tensor-map (nl-llm-convert-build-tensor-map "GEMMA_EMBEDDING" 4))
       (count 0))
  (dolist (case cases)
    (let* ((modules
            (mapcar (lambda (module-path)
                      (cons module-path
                            (mapcar (lambda (entry)
                                      (cons (nth 1 entry) (nth 2 entry)))
                                    (cl-remove-if-not
                                     (lambda (entry)
                                       (equal (car entry) module-path))
                                     (gethash "tensor_entries" case)))))
                    (gethash "module_paths" case)))
           (actual
            (condition-case err
                (list :outputs
                      (mapcar (lambda (pair) (list (car pair) (cdr pair)))
                              (nl-llm-convert-embedding-gemma-extra-tensors
                               modules tensor-map)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "EmbeddingGemma tensors case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (equal (cadr actual) (gethash "outputs" expected))
          (error "EmbeddingGemma tensors case %s expected %S, got %S"
                 (gethash "label" case) (gethash "outputs" expected) actual)))
      (setq count (1+ count))))
  (princ (format "EmbeddingGemma tensor parity: %d cases passed\n" count)))

;;; convert-embedding-gemma-tensors-test.el ends here
