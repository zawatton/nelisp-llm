;;; convert-jamba-vocab-test.el --- Jamba vocab parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-jamba)

(let* ((path (or (getenv "CONVERT_JAMBA_VOCAB_CASES")
                 "/tmp/convert-jamba-vocab-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((actual
            (mapcar (lambda (operation)
                      (cons (symbol-name (car operation)) (cdr operation)))
                    (nl-llm-convert-jamba-vocab-operations
                     (gethash "tokenizer_model_present" case))))
           (expected (gethash "operations" (gethash "expected" case))))
      (unless (equal actual expected)
        (error "Jamba vocab case %s: expected %S, got %S"
               (gethash "label" case) expected actual))
      (setq count (1+ count))))
  (princ (format "Jamba vocab parity: %d cases\n" count)))

;;; convert-jamba-vocab-test.el ends here
