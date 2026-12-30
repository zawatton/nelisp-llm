;;; convert-base-filter-test.el --- ModelBase tensor filter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'json)
(require 'nl-llm-convert-base)

(let* ((path (or (getenv "CONVERT_BASE_FILTER_CASES")
                 "/tmp/convert-base-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((name (gethash "name" case))
           (expected (gethash "expected" case))
           (actual (nl-llm-convert-filter-base-tensor-name name)))
      (unless (equal actual expected)
        (error "Base tensor-filter case %S: expected %S, got %S" name expected actual))
      (unless (eq (gethash "sentinel_retained" case) t)
        (error "b13726 filter did not retain tensor loader for %S" name))
      (setq count (1+ count))))
  (princ (format "base tensor-filter parity: %d cases\n" count)))

;;; convert-base-filter-test.el ends here
