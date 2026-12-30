;;; convert-gemma4-unified-suppress-test.el --- Gemma4 Unified config parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(defun convert-gemma4-unified-test--json-value (value)
  "Make parsed JSON VALUE serializable without conflating null and []."
  (cond ((eq value :null) nil)
        ((hash-table-p value)
         (let ((copy (make-hash-table :test 'equal)))
           (maphash (lambda (key item)
                      (puthash key (convert-gemma4-unified-test--json-value item) copy))
                    value)
           copy))
        ((listp value) (vconcat (mapcar #'convert-gemma4-unified-test--json-value value)))
        (t value)))

(let* ((path (or (getenv "CONVERT_GEMMA4_UNIFIED_SUPPRESS_CASES")
                 "/tmp/convert-gemma4-unified-suppress-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((directory (make-temp-file "nl-llm-gemma4-unified-" t))
           (config-missing
            (not (nl-llm-convert--python-truthy-p (gethash "has_config" case))))
           (config (gethash "config" case))
           (expected-value (gethash "expected" case))
           (expected (if (and (hash-table-p expected-value)
                              (gethash "null" expected-value))
                         :null expected-value)))
      (unwind-protect
          (progn
            (unless config-missing
              (with-temp-file (expand-file-name "generation_config.json" directory)
                (insert (json-encode
                         (convert-gemma4-unified-test--json-value config)))))
            (let* ((actual (nl-llm-convert-gemma4-unified-suppress-tokens directory))
                   (actual-operations
                    (nl-llm-convert-gemma4-unified-suppress-operations actual))
                   (expected-operations
                    (unless (eq expected :null)
                      (list (cons 'add_suppress_tokens expected)))))
              (unless (equal actual expected)
                (error "Gemma4 Unified suppress case %s expected %S, got %S"
                       (gethash "label" case) expected actual))
              (unless (equal actual-operations expected-operations)
                (error "Gemma4 Unified suppress writer case %s expected %S, got %S"
                       (gethash "label" case) expected-operations actual-operations))))
        (delete-directory directory t)))
    (setq count (1+ count)))
  (princ (format "Gemma4 Unified suppress-token parity: %d cases passed\n" count)))

;;; convert-gemma4-unified-suppress-test.el ends here
