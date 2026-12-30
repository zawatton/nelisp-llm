;;; convert-jais-alibi-test.el --- Jais ALiBi parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jais)

(let* ((path (or (getenv "CONVERT_JAIS_ALIBI_CASES")
                 "/tmp/convert-jais-alibi-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (error-value (gethash "error" expected))
           (actual
            (condition-case err
                (list :max-alibi-bias
                      (nl-llm-convert-jais-alibi-bias
                       (gethash "head_count" case)
                       (gethash "values" case)))
              (error (list :error (error-message-string err)))))
           (head-count (gethash "head_count" case))
           (values (gethash "values" case)))
      (if error-value
          (unless (equal actual (list :error error-value))
            (error "Jais ALiBi case %s: expected error %S, got %S"
                   (gethash "label" case) error-value actual))
        (unless (equal (cadr actual) (gethash "max_alibi_bias" expected))
          (error "Jais ALiBi case %s (heads %d, slope %S): expected %S, got %S"
                 (gethash "label" case) head-count values
                 (gethash "max_alibi_bias" expected) actual)))
      (setq count (1+ count))))
  (princ (format "Jais ALiBi parity: %d cases passed\n" count)))

;;; convert-jais-alibi-test.el ends here
