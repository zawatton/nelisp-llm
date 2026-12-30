;;; convert-jais-modify-test.el --- Jais tensor modification parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_MODIFY_CASES")
                 "/tmp/convert-jais-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (tensor-map (nl-llm-convert-build-tensor-map "JAIS" 4))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (error-value (gethash "error" expected))
           (bid (gethash "bid" case))
           (bid (if (eq bid :null) nil bid))
           (actual
            (condition-case err
                (nl-llm-convert-jais-modify-step
                 (gethash "name" case) (gethash "data" case) bid
                 (gethash "hparams" case) tensor-map
                 (gethash "embeddings_scale" case)
                 (gethash "width_scale" case)
                 (gethash "max_alibi_bias" case))
              (error (list :error (error-message-string err)))))
           (outputs (gethash "outputs" expected)))
      (if error-value
          (unless (equal actual (list :error error-value))
            (error "Jais modify case %s: expected error %S, got %S"
                   (gethash "label" case) error-value actual))
        (let ((actual-outputs
               (mapcar (lambda (pair) (list (car pair) (cdr pair)))
                       (plist-get actual :outputs))))
          (unless (and (equal actual-outputs outputs)
                       (equal (plist-get actual :max-alibi-bias)
                              (gethash "max_alibi_bias" expected)))
            (error "Jais modify case %s: expected %S, got %S"
                   (gethash "label" case) expected actual))))
      (setq count (1+ count))))
  (princ (format "Jais modify parity: %d cases passed\n" count)))

;;; convert-jais-modify-test.el ends here
