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
                 (gethash "label" case) (gethash "map" expected) actual))
        (let* ((state (nl-llm-convert-granite4-projector-state
                       (gethash "config" case)))
               (expected-prefixes (gethash "tensor_prefix_map" expected))
               (actual-prefixes (plist-get state :tensor-prefix-map))
               (prefixes-match
                (= (hash-table-count expected-prefixes)
                   (hash-table-count actual-prefixes))))
          (maphash (lambda (key value)
                     (unless (equal value (gethash key actual-prefixes :missing))
                       (setq prefixes-match nil)))
                   expected-prefixes)
          (unless (and (= (plist-get state :n-proj) (gethash "n_proj" expected))
                       prefixes-match
                       (equal (plist-get state :vision-feature-layers)
                              (gethash "vision_feature_layers" expected))
                       (equal (plist-get state :spatial-offsets)
                              (gethash "spatial_offsets" expected)))
            (error "Granite4 projector state case %s expected %S/%S/%S/%S, got %S"
                   (gethash "label" case) (gethash "n_proj" expected)
                   expected-prefixes (gethash "vision_feature_layers" expected)
                   (gethash "spatial_offsets" expected) state)))))
    (setq count (1+ count)))
  (princ (format "Granite4 projector-map parity: %d cases passed\n" count)))

;;; convert-granite4-projector-map-test.el ends here
