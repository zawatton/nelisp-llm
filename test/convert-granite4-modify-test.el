;;; convert-granite4-modify-test.el --- Granite4 tensor name parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-granite)

(let* ((path (or (getenv "CONVERT_GRANITE4_MODIFY_CASES")
                 "/tmp/convert-granite4-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((prefix-map
            (mapcar (lambda (entry) (cons (car entry) (cadr entry)))
                    (gethash "prefix_map" case)))
           (bid (gethash "bid" case))
           (actual (condition-case err
                       (nl-llm-convert-granite4-mmproj-modify-step
                        (gethash "name" case) (gethash "data" case)
                        (if (eq bid :null) nil bid) prefix-map)
                     (error (list :error
                                  (replace-regexp-in-string
                                   "[‘’]" "'" (error-message-string err))))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-outputs
            (mapcar (lambda (item)
                      (list (car item) (cadr item)
                            (if (eq (caddr item) :null) nil (caddr item))))
                    (gethash "outputs" expected)))
           (actual-outputs
            (mapcar (lambda (item)
                      (list (car item) (cdr item) (plist-get actual :bid)))
                    (plist-get actual :outputs))))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Granite4 tensor case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (equal actual-outputs expected-outputs)
          (error "Granite4 tensor case %s expected %S, got %S"
                 (gethash "label" case) expected-outputs actual-outputs))))
    (setq count (1+ count)))
  (princ (format "Granite4 tensor-name rewrite parity: %d cases passed\n" count)))

;;; convert-granite4-modify-test.el ends here
