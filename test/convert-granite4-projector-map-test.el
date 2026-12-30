;;; convert-granite4-projector-map-test.el --- Granite4 map parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-granite)

(let* ((path (or (getenv "CONVERT_GRANITE4_PROJECTOR_MAP_CASES")
                 "/tmp/convert-granite4-projector-map-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual (condition-case err
                       (list :map
                             (nl-llm-convert-granite4-normalized-projector-map
                              (gethash "config" case)))
                     (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Granite4 projector-map case %s expected %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (and (eq (car-safe actual) :map)
                     (equal (cadr actual) (gethash "map" expected)))
          (error "Granite4 projector-map case %s expected %S, got %S"
                 (gethash "label" case) (gethash "map" expected) actual))))
    (setq count (1+ count)))
  (princ (format "Granite4 projector-map parity: %d cases passed\n" count)))

;;; convert-granite4-projector-map-test.el ends here
