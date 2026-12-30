;;; convert-januspro-init-test.el --- Janus-Pro init parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-januspro)

(let* ((path (or (getenv "CONVERT_JANUSPRO_INIT_CASES")
                 "/tmp/convert-januspro-init-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (actual
            (condition-case err
                (list :hparams
                      (nl-llm-convert-januspro-vision-initialize-hparams hparams))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-hparams (gethash "hparams" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Janus-Pro init case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car actual) :hparams)
                     (equal (json-serialize (cadr actual))
                            (json-serialize expected-hparams)))
          (error "Janus-Pro init case %s: expected %S, got %S"
                 (gethash "label" case) expected-hparams actual)))
      (setq count (1+ count))))
  (princ (format "Janus-Pro init parity: %d cases\n" count)))

;;; convert-januspro-init-test.el ends here
