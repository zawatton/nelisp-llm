;;; convert-gemma-modify-test.el --- Gemma tensor modification parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA_MODIFY_CASES")
                 "/tmp/convert-gemma-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((tensor-map (nl-llm-convert-build-tensor-map
                        (if (equal (gethash "model" case) "GemmaModel")
                            "GEMMA" "GEMMA2") 4))
           (bid (gethash "bid" case))
           (bid (if (eq bid :null) nil bid))
           (actual (condition-case err
                       (nl-llm-convert-gemma-modify-step
                        (gethash "name" case) (gethash "data" case) tensor-map)
                     (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (error-value (gethash "error" expected)))
      (if error-value
          (unless (equal actual (list :error error-value))
            (error "Gemma modify case %s: expected error %S, got %S"
                   (gethash "label" case) error-value actual))
        (let ((outputs (mapcar (lambda (pair) (list (car pair) (cdr pair)))
                               (plist-get actual :outputs))))
          (unless (equal outputs (gethash "outputs" expected))
            (error "Gemma modify case %s: expected %S, got %S"
                   (gethash "label" case) (gethash "outputs" expected) outputs))))
      (setq count (1+ count))))
  (princ (format "Gemma modify parity: %d cases passed\n" count)))

;;; convert-gemma-modify-test.el ends here
