;;; convert-gemma4-dspark-extra-test.el --- Gemma4 DSpark extra tensor parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_DSPARK_EXTRA_CASES")
                 "/tmp/convert-gemma4-dspark-extra-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (actual
            (condition-case err
                (list :outputs
                      (let ((result (nl-llm-convert-gemma4-dspark-extra-tensor
                                     (gethash "hparams" case)
                                     (gethash "rope_parameters" case))))
                        (if result (list (list (plist-get result :name)
                                               (plist-get result :data))) nil)))
              (error (list :error
                           (replace-regexp-in-string
                            "[‘’]" "'" (error-message-string err))))))
           (outputs (mapcar (lambda (item)
                              (list (car item) (cadr item)))
                            (gethash "outputs" expected))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 DSpark extra case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :outputs) (equal (cadr actual) outputs))
          (error "Gemma4 DSpark extra case %s expected %S, got %S"
                 (gethash "label" case) outputs actual))))
    (setq count (1+ count)))
  (princ (format "Gemma4 DSpark extra tensor parity: %d cases passed\n" count)))

;;; convert-gemma4-dspark-extra-test.el ends here
