;;; convert-gate-up-fusion-test.el --- expert gate/up fusion parity -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_GATE_UP_FUSION_CASES"))
       (cases (with-temp-buffer
                (insert-file-contents file)
                (json-parse-buffer :array-type 'list :object-type 'hash-table
                                   :false-object :false :null-object :null)))
       (count 0))
  (dolist (case cases)
    (let ((mapping (make-hash-table :test 'equal))
          (items nil))
      (dolist (row (gethash "mapping" case))
        (puthash (gethash "source" row)
                 (cons (gethash "type" row) (gethash "target" row)) mapping))
      (dolist (item (gethash "tensors" case))
        (push (list :name (gethash "name" item) :dtype (gethash "dtype" item)) items))
      (let* ((actual (condition-case error-data
                         (list :ok
                               (nl-llm-convert-prepare-gate-up-fusion-plan
                                (nl-llm-convert-tensor-map--make :mapping mapping)
                                (nreverse items)
                                (not (eq (gethash "fuse_gate_up" case) :false))
                                (not (eq (gethash "fp8_as_q8" case) :false))))
                       (error (list :error (error-message-string error-data)))))
             (expected (gethash "expected" case)))
        (if (gethash "error" expected)
            (unless (and (eq (car actual) :error)
                         (equal (cadr actual) (gethash "error" expected)))
              (error "gate/up error mismatch in %s: %S / %S"
                     (gethash "name" case) actual expected))
          (let ((layers (cadr actual)))
            (unless (and (eq (car actual) :ok)
                         (equal layers (gethash "layers" expected)))
              (error "gate/up fusion mismatch in %s: %S / %S"
                     (gethash "name" case) layers expected))
            (unless (= (length layers) (length (gethash "warnings" expected)))
              (error "gate/up FP8 warning mismatch in %s: %S / %S"
                     (gethash "name" case) layers expected))))
        (setq count (1+ count)))))
  (princ (format "gate/up fusion plan parity: %d cases\n" count)))
;;; convert-gate-up-fusion-test.el ends here
