;;; convert-gemma3n-stack-test.el --- Gemma3n matrix stack parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3N_STACK_CASES")
                 "/tmp/convert-gemma3n-stack-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((matrices
            (mapcar (lambda (matrix)
                      (list :shape (gethash "shape" matrix)
                            :data (gethash "data" matrix)))
                    (gethash "matrices" case)))
           (actual
            (condition-case err
                (let ((tensor (nl-llm-convert-gemma3n-stack-matrices matrices)))
                  (if tensor
                      (list :shape (plist-get tensor :shape)
                            :data (plist-get tensor :data))
                    (list :none t)))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (want
            (cond ((gethash "error" expected)
                   (list :error (gethash "error" expected)))
                  ((gethash "none" expected) (list :none t))
                  (t (list :shape (gethash "shape" expected)
                           :data (gethash "data" expected))))))
      (unless (equal actual want)
        (error "Gemma3n stack case %s expected %S, got %S"
               (gethash "label" case) want actual)))
    (setq count (1+ count)))
  (princ (format "Gemma3n stack parity: %d cases passed\n" count)))

;;; convert-gemma3n-stack-test.el ends here
