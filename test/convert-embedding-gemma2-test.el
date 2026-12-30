;;; convert-embedding-gemma2-test.el --- EmbeddingGemma2 parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_EMBEDDING_GEMMA2_CASES")
                 "/tmp/convert-embedding-gemma2-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (cl-labels ((normalize (value)
               (cond ((hash-table-p value)
                      (let (pairs)
                        (maphash (lambda (key item) (push (cons key (normalize item)) pairs)) value)
                        (sort pairs (lambda (left right) (string< (car left) (car right))))))
                     ((consp value) (mapcar #'normalize value))
                     (t value))))
    (dolist (case cases)
      (let* ((expected (gethash "expected" case))
             (expected-error (gethash "error" expected))
             (hparams (gethash "hparams" case))
             (actual (condition-case err
                         (let ((operations
                                (nl-llm-convert-embedding-gemma2-gguf-operations hparams)))
                           (nl-llm-convert-embedding-gemma2-init-hparams hparams)
                           (list :hparams hparams :calls operations
                                 :extra-tensors
                                 (nl-llm-convert-embedding-gemma2-extra-tensors)))
                       (error (list :error
                                    (replace-regexp-in-string
                                     "[‘’]" "'" (error-message-string err))))))
             (label (gethash "label" case)))
        (if expected-error
            (unless (equal actual (list :error expected-error))
              (error "EmbeddingGemma2 case %s expected error %S, got %S"
                     label expected-error actual))
          (progn
            (unless (equal (normalize (plist-get actual :hparams))
                           (normalize (gethash "hparams" expected)))
              (error "EmbeddingGemma2 hparams case %s expected %S, got %S"
                     label (gethash "hparams" expected) (plist-get actual :hparams)))
            (let ((calls (mapcar (lambda (call) (cons (intern (car call)) (cdr call)))
                                 (gethash "calls" expected))))
              (unless (equal (plist-get actual :calls) calls)
                (error "EmbeddingGemma2 parameters case %s expected %S, got %S"
                       label calls (plist-get actual :calls))))
            (unless (null (plist-get actual :extra-tensors))
              (error "EmbeddingGemma2 extra tensors should be empty")))))
      (setq count (1+ count))))
  (princ (format "EmbeddingGemma2 parity: %d cases passed\n" count)))

;;; convert-embedding-gemma2-test.el ends here
