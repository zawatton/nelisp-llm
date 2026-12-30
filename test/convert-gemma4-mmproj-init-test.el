;;; convert-gemma4-mmproj-init-test.el --- Gemma4 mmproj init parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_MMPROJ_INIT_CASES")
                 "/tmp/convert-gemma4-mmproj-init-cases.json"))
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
             (actual (condition-case err
                         (nl-llm-convert-gemma4-vision-audio-init-hparams
                          (gethash "vision_hparams" case) (gethash "audio_hparams" case))
                       (error (list :error
                                    (replace-regexp-in-string
                                     "[‘’]" "'" (error-message-string err))))))
             (label (gethash "label" case)))
        (if expected-error
            (unless (equal actual (list :error expected-error))
              (error "Gemma4 mmproj init case %s expected error %S, got %S"
                     label expected-error actual))
          (let ((actual-state (make-hash-table :test 'equal)))
            (puthash "vision_hparams" (plist-get actual :vision-hparams) actual-state)
            (puthash "audio_hparams" (plist-get actual :audio-hparams) actual-state)
            (puthash "has_audio_encoder"
                     (if (eq (plist-get actual :has-audio-encoder) t) t :false) actual-state)
            (unless (equal (normalize actual-state) (normalize expected))
              (error "Gemma4 mmproj init case %s expected %S, got %S"
                     label expected actual-state)))))
      (setq count (1+ count))))
  (princ (format "Gemma4 mmproj init parity: %d cases passed\n" count)))

;;; convert-gemma4-mmproj-init-test.el ends here
