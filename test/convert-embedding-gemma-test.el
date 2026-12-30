;;; convert-embedding-gemma-test.el --- EmbeddingGemma parameter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_EMBEDDING_GEMMA_CASES")
                 "/tmp/convert-embedding-gemma-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (list :calls
                      (nl-llm-convert-embedding-gemma-gguf-operations
                       (gethash "hparams" case) (gethash "block_count" case)
                       (gethash "rope_parameters" case) (gethash "file_type" case)
                       (gethash "original_config" case)
                       (gethash "dense_enabled" case)
                       (gethash "dense_dimensions" case)
                       (gethash "modules" case)
                       (gethash "pooling_configs" case)
                       (gethash "embedding_config" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "EmbeddingGemma case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((calls (mapcar (lambda (call)
                               (let ((name (intern (car call))))
                                 (cons name
                                       (if (memq name '(add_pooling_type
                                                        add_classifier_pooling_type))
                                           (list (nth (car (cdr call))
                                                      '(nil MEAN CLS LAST)))
                                         (cdr call)))))
                             (gethash "calls" expected))))
          (unless (and (eq (car-safe actual) :calls)
                       (equal (cadr actual) calls))
            (error "EmbeddingGemma case %s expected %S, got %S"
                   (gethash "label" case) calls actual))))
      (setq count (1+ count))))
  (princ (format "EmbeddingGemma parameter parity: %d cases passed\n" count)))

;;; convert-embedding-gemma-test.el ends here
