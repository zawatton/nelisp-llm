;;; convert-qkv-fusion-test.el --- QKV fusion plan parity -*- lexical-binding: t; -*-
;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
(require 'json)
(require 'nl-llm-convert-base)
(let* ((file (getenv "CONVERT_QKV_FUSION_CASES"))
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
      (let* ((plan (nl-llm-convert-prepare-qkv-fusion-plan
                    (nl-llm-convert-tensor-map--make :mapping mapping)
                    (nreverse items)
                    (not (eq (gethash "fuse_qkv" case) :false))
                    (not (eq (gethash "supports_qkv" case) :false))
                    (not (eq (gethash "fp8_as_q8" case) :false))))
             (expected (gethash "expected" case)))
        (dolist (key '("weights" "biases"))
          (unless (equal (plist-get plan (if (equal key "weights") :weights :biases))
                         (gethash key expected))
            (error "QKV fusion mismatch in %s (%s): %S / %S"
                   (gethash "name" case) key plan expected)))
        (unless (= (length (plist-get plan :fp8-skipped))
                   (length (gethash "warnings" expected)))
          (error "QKV fusion FP8 skip mismatch in %s: %S / %S"
                 (gethash "name" case) plan expected))
        (setq count (1+ count)))))
  (princ (format "QKV fusion plan parity: %d cases\n" count)))
;;; convert-qkv-fusion-test.el ends here
