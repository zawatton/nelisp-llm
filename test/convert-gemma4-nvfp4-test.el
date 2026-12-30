;;; convert-gemma4-nvfp4-test.el --- Gemma4 NVFP4 folding parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_NVFP4_CASES")
                 "/tmp/convert-gemma4-nvfp4-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (actual
            (condition-case err
                (mapcar (lambda (record) (list (car record) (nth 2 record)))
                        (plist-get
                         (nl-llm-convert-gemma4-nvfp4-plan
                          nil (gethash "records" case) (gethash "hparams" case))
                         :records))
              (error (list :error (error-message-string err)))))
           (records (gethash "records" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 NVFP4 case %s expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (unless (equal actual records)
          (error "Gemma4 NVFP4 case %s expected %S, got %S"
                 (gethash "label" case) records actual))))
    (setq count (1+ count)))
  (princ (format "Gemma4 NVFP4 parity: %d cases passed\n" count)))

;;; convert-gemma4-nvfp4-test.el ends here
