;;; convert-januspro-vision-filter-test.el --- Janus-Pro vision filter parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-januspro)

(let* ((path (or (getenv "CONVERT_JANUSPRO_VISION_FILTER_CASES")
                 "/tmp/convert-januspro-vision-filter-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((sentinel (make-symbol "generator"))
           (result (nl-llm-convert-januspro-vision-filter-tensor
                    (cons (gethash "name" case) sentinel)))
           (actual (if result (list (car result) (eq (cdr result) sentinel)) nil))
           (expected (gethash "expected" case)))
      (when (eq expected :null) (setq expected nil))
      (unless (equal actual expected)
        (error "Janus-Pro vision-filter case %s: expected %S, got %S"
               (gethash "label" case) expected actual))
      (setq count (1+ count))))
  (princ (format "Janus-Pro vision-filter parity: %d cases\n" count)))

;;; convert-januspro-vision-filter-test.el ends here
