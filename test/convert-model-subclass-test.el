;;; convert-model-subclass-test.el --- ModelBase subclass parity -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_MODEL_SUBCLASS_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (actual (condition-case error-data
                       (list :ok (nl-llm-convert-validate-model-subclass
                                  (gethash "class_name" case)
                                  (gethash "own_model_arch" case)))
                     (error (list :error (error-message-string error-data))))))
      (if (eq (gethash "ok" expected) t)
          (unless (and (eq (car actual) :ok) (eq (cadr actual) t))
            (error "ModelBase subclass check mismatch in %s" (gethash "name" case)))
        (unless (and (eq (car actual) :error)
                     (equal (cadr actual) (gethash "error" expected)))
          (error "ModelBase subclass error mismatch in %s: %S / %S"
                 (gethash "name" case) actual expected)))
      (setq count (1+ count))))
  (princ (format "ModelBase subclass validation parity: %d cases\n" count)))
;;; convert-model-subclass-test.el ends here
