;;; convert-gemma3n-init-test.el --- Gemma3n initialization parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3N_INIT_CASES")
                 "/tmp/convert-gemma3n-init-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (actual
            (condition-case err
                (list :state (nl-llm-convert-gemma3n-init-state
                              (gethash "hparams" case)))
              (error (list :error (error-message-string err)))))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma3n init case %s expected %S, got %S"
                   (gethash "label" case) expected actual))
        (let ((state (plist-get actual :state)))
          (unless (and (eq (car-safe actual) :state)
                       (equal (plist-get state :altup-proj) '(nil nil nil))
                       (equal (plist-get state :altup-unembd) '(nil nil nil))
                       (equal (gethash "altup_proj_numel" expected) '(0 0 0))
                       (equal (gethash "altup_unembd_numel" expected) '(0 0 0)))
            (error "Gemma3n init case %s expected %S, got %S"
                   (gethash "label" case) expected actual)))))
    (setq count (1+ count)))
  (princ (format "Gemma3n init parity: %d cases passed\n" count)))

;;; convert-gemma3n-init-test.el ends here
