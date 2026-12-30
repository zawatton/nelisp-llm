;;; convert-januspro-vision-test.el --- Janus-Pro vision parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-januspro)

(let* ((path (or (getenv "CONVERT_JANUSPRO_VISION_CASES")
                 "/tmp/convert-januspro-vision-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (list :operations
                      (nl-llm-convert-januspro-vision-gguf-operations
                       (gethash "file_type" case)
                       (gethash "vision_hparams" case)
                       (gethash "n_embd_text" case)
                       '("num_hidden_layers" "num_layers")
                       (gethash "preprocessor_config" case)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-operations (gethash "operations" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Janus-Pro vision case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (and (eq (car actual) :operations)
                       (equal operations expected-operations))
            (error "Janus-Pro vision case %s: expected %S, got %S"
                   (gethash "label" case) expected-operations operations))))
      (setq count (1+ count))))
  (princ (format "Janus-Pro vision parameter parity: %d cases\n" count)))

;;; convert-januspro-vision-test.el ends here
