;;; convert-jais-init-test.el --- Jais constructor parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_INIT_CASES")
                 "/tmp/convert-jais-init-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (nl-llm-convert-jais-init-state (gethash "hparams" case))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (error-value (gethash "error" expected)))
      (if error-value
          (unless (equal actual (list :error error-value))
            (error "Jais init case %s: expected error %S, got %S"
                   (gethash "label" case) error-value actual))
        (unless (and (equal (plist-get actual :embeddings-scale)
                            (gethash "embeddings_scale" expected))
                     (equal (plist-get actual :width-scale)
                            (gethash "width_scale" expected))
                     (equal (plist-get actual :max-alibi-bias)
                            (gethash "max_alibi_bias" expected)))
          (error "Jais init case %s: expected %S, got %S"
                 (gethash "label" case) expected actual)))
      (setq count (1+ count))))
  (princ (format "Jais init parity: %d cases passed\n" count)))

;;; convert-jais-init-test.el ends here
