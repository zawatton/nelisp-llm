;;; convert-hadamard-metadata-test.el --- Hadamard metadata parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.

(require 'json)
(require 'nl-llm-convert-base)

(let* ((path (or (getenv "CONVERT_HADAMARD_METADATA_CASES")
                 "/tmp/convert-hadamard-metadata-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((architecture (gethash "architecture" case "LLAMA"))
           (manifest (gethash "manifest" case))
           (manifest (if (eq manifest :null) nil manifest))
           (tensor-map (nl-llm-convert-build-tensor-map architecture 4))
           (actual
            (condition-case err
                (list :operations
                      (nl-llm-convert-hadamard-metadata-operations
                       manifest architecture tensor-map
                       (gethash "qkv_layers" case)
                       (gethash "hparams" case)
                       (gethash "model_tensor_names" case)
                       (eq (gethash "gdn_v_grouped" case) t)
                       "/tmp/model/hadamard_packing.json"))
              (error (list :error (error-message-string err)))))
           (expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (expected-operations (gethash "operations" expected)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Hadamard metadata case %s: expected error %S, got %S"
                   (gethash "label" case) expected-error actual))
        (let ((operations
               (mapcar (lambda (operation)
                         (cons (symbol-name (car operation)) (cdr operation)))
                       (cadr actual))))
          (unless (and (eq (car actual) :operations)
                       (equal operations expected-operations))
            (error "Hadamard metadata case %s: expected %S, got %S"
                   (gethash "label" case) expected-operations operations))))
      (setq count (1+ count))))
  (princ (format "Hadamard metadata parity: %d cases\n" count)))

;;; convert-hadamard-metadata-test.el ends here
