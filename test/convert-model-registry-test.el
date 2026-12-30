;;; convert-model-registry-test.el --- ModelBase registry parity -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_MODEL_REGISTRY_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table)))
       (count 0))
  (dolist (case cases)
    (let* ((registry (nl-llm-convert-model-registry-new))
           (expected (gethash "expected" case))
           (registration-error nil))
      (dolist (registration (gethash "registrations" case))
        (unless registration-error
          (condition-case error-data
              (nl-llm-convert-model-registry-register
               registry (gethash "model_arch" registration)
               (gethash "class" registration) (gethash "names" registration))
            (error (setq registration-error (error-message-string error-data))))))
      (if (gethash "error" expected)
          (unless (equal registration-error (gethash "error" expected))
            (error "Registration error mismatch in %s: %S / %S"
                   (gethash "name" case) registration-error expected))
        (when registration-error
          (error "Unexpected registration error in %s: %s"
                 (gethash "name" case) registration-error))
        (dolist (kind '("TEXT" "MMPROJ"))
          (let ((actual (gethash kind registry))
                (wanted (gethash kind (gethash "registry" expected))))
            (unless (and (= (hash-table-count actual) (hash-table-count wanted))
                         (let ((ok t))
                           (maphash (lambda (key value)
                                      (unless (equal value (gethash key wanted))
                                        (setq ok nil))) actual)
                           ok))
              (error "Registry mismatch in %s for %s" (gethash "name" case) kind))))
        (unless (equal (nl-llm-convert-model-registry-lines registry)
                       (gethash "log_lines" expected))
          (error "Registry print mismatch in %s: %S / %S"
                 (gethash "name" case)
                 (nl-llm-convert-model-registry-lines registry)
                 (gethash "log_lines" expected)))
        (cl-loop for query in (gethash "queries" case)
                 for wanted in (gethash "queries" expected)
                 do (let ((actual
                           (condition-case error-data
                               (list :class
                                     (nl-llm-convert-model-registry-lookup
                                      registry (gethash "arch" query)
                                      (gethash "type" query)))
                             (error (list :error (error-message-string error-data))))))
                      (if (gethash "error" wanted)
                          (unless (and (eq (car actual) :error)
                                       (equal (cadr actual) (gethash "error" wanted)))
                            (error "Registry lookup error mismatch in %s: %S / %S"
                                   (gethash "name" case) actual wanted))
                        (unless (and (eq (car actual) :class)
                                     (equal (cadr actual) (gethash "class" wanted)))
                          (error "Registry lookup mismatch in %s: %S / %S"
                                 (gethash "name" case) actual wanted))))))
      (setq count (1+ count))))
  (princ (format "ModelBase registration parity: %d cases\n" count)))
;;; convert-model-registry-test.el ends here
