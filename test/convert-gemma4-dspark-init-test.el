;;; convert-gemma4-dspark-init-test.el --- Gemma4 DSpark init parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'nl-llm-convert-gemma)

(let* ((path (or (getenv "CONVERT_GEMMA4_DSPARK_INIT_CASES")
                 "/tmp/convert-gemma4-dspark-init-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (cl-labels ((normalize (value)
               (cond
                ((hash-table-p value)
                 (let (pairs)
                   (maphash (lambda (key item)
                              (push (cons key (normalize item)) pairs)) value)
                   (sort pairs (lambda (left right) (string< (car left) (car right))))))
                ((consp value) (mapcar #'normalize value))
                (t value))))
  (dolist (case cases)
    (let* ((expected (gethash "expected" case))
           (expected-error (gethash "error" expected))
           (actual
            (condition-case err
                (let* ((state (nl-llm-convert-gemma4-dspark-init-state
                                     (gethash "hparams" case)
                                     (gethash "block_count" case)
                                     (let ((names (make-hash-table :test 'equal)))
                                       (dolist (name (gethash "model_tensor_names" case))
                                         (puthash name t names))
                                       names)))
                             (result (make-hash-table :test 'equal)))
                        (puthash "dflash_config" (plist-get state :dflash-config) result)
                        (puthash "rope_parameters" (plist-get state :rope-parameters) result)
                        result)
              (error (list :error
                           (replace-regexp-in-string
                            "[‘’]" "'" (error-message-string err))))))
           (label (gethash "label" case)))
      (if expected-error
          (unless (equal actual (list :error expected-error))
            (error "Gemma4 DSpark init case %s expected error %S, got %S"
                   label expected-error actual))
        (unless (and (hash-table-p actual)
                     (equal (normalize actual) (normalize (gethash "state" expected))))
          (error "Gemma4 DSpark init case %s expected %S, got %S"
                 label (gethash "state" expected) actual))))
    (setq count (1+ count)))
  (princ (format "Gemma4 DSpark init parity: %d cases passed\n" count))))

;;; convert-gemma4-dspark-init-test.el ends here
