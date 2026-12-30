;;; convert-gemma4-extra-test.el --- Gemma4 extra tensor parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_EXTRA_CASES")
                 "/tmp/convert-gemma4-extra-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (actual
            (condition-case err
                (let ((result (nl-llm-convert-gemma4-extra-tensor
                               (gethash "hparams" case))))
                  (list :outputs
                        (list (list (plist-get result :name)
                                    (plist-get result :data)))))
              (error (list :error (error-message-string err)))))
           (want (if expected-error
                     (list :error expected-error)
                   (list :outputs (gethash "outputs" expected)))))
      (unless (equal actual want)
        (error "Gemma4 extra tensor case %s expected %S, got %S"
               (gethash "label" case) want actual)))
    (setq count (1+ count)))
  (princ (format "Gemma4 extra tensor parity: %d cases passed\n" count)))

;;; convert-gemma4-extra-test.el ends here
