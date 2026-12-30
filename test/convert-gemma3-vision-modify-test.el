;;; convert-gemma3-vision-modify-test.el --- Gemma3 vision modify parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA3_VISION_MODIFY_CASES")
                 "/tmp/convert-gemma3-vision-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (tensor-map (nl-llm-convert-build-tensor-map "MMPROJ" 4))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (condition-case err
                (let* ((result (nl-llm-convert-gemma3-vision-modify-step
                                (gethash "name" case) (gethash "data" case)
                                tensor-map))
                       (outputs (mapcar (lambda (pair)
                                          (list (car pair) (cdr pair)))
                                        (plist-get result :outputs))))
                  (list :outputs outputs))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma3 vision modify case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (equal (cadr actual) (gethash "outputs" expected))
          (error "Gemma3 vision modify case %s expected %S, got %S"
                 (gethash "label" case) (gethash "outputs" expected) actual)))
      (setq count (1+ count))))
  (princ (format "Gemma3 vision modify parity: %d cases passed\n" count)))

;;; convert-gemma3-vision-modify-test.el ends here
