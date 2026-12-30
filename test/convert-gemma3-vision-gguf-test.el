;;; convert-gemma3-vision-gguf-test.el --- Gemma3 vision metadata parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3_VISION_GGUF_CASES")
                 "/tmp/convert-gemma3-vision-gguf-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (list :calls
                      (nl-llm-convert-gemma3-vision-gguf-operations
                       (gethash "file_type" case) (gethash "hparams" case)
                       (gethash "n_embd_text" case) (gethash "block_count" case)
                       (gethash "preprocessor_config" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma3 vision metadata case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((calls (mapcar (lambda (call)
                               (cons (intern (car call)) (cdr call)))
                             (gethash "calls" expected))))
          (unless (and (eq (car-safe actual) :calls)
                       (equal (cadr actual) calls))
            (error "Gemma3 vision metadata case %s expected %S, got %S"
                   (gethash "label" case) calls actual))))
      (setq count (1+ count))))
  (princ (format "Gemma3 vision metadata parity: %d cases passed\n" count)))

;;; convert-gemma3-vision-gguf-test.el ends here
