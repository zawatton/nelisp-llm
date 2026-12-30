;;; convert-jamba-modify-test.el --- Jamba tensor rewrite parity -*- lexical-binding: t; -*-
;;; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.

(require 'json)
(require 'cl-lib)
(require 'nl-llm-convert-jamba)

(let* ((path (or (getenv "CONVERT_JAMBA_MODIFY_CASES")
                 "/tmp/convert-jamba-modify-cases.json"))
       (cases (with-temp-buffer
                (insert-file-contents path)
                (json-parse-buffer :object-type 'hash-table :array-type 'list)))
       (count 0))
  (dolist (case cases)
    (let* ((hparams (gethash "hparams" case))
           (blocks (gethash "blocks" case))
           (tensor-map (nl-llm-convert-build-tensor-map "JAMBA" blocks))
           (state nil)
           (steps (gethash "steps" case))
           (actual nil))
      (condition-case err
          (dolist (step steps)
            (let* ((bid (gethash "bid" step))
                   (bid (if (eq bid :null) nil bid))
                   (result
                    (nl-llm-convert-jamba-modify-step
                     (gethash "name" step) (gethash "data" step) bid
                     hparams blocks tensor-map state)))
              (setq state (plist-get result :state))
              (push (list :outputs (mapcar (lambda (pair)
                                             (list (car pair) (cdr pair)))
                                           (plist-get result :outputs))
                          :pending
                          (if (null state) :null
                            (mapcar (lambda (bucket)
                                      (mapcar (lambda (pair)
                                                (list (car pair) (cdr pair)))
                                              bucket))
                                    (append state nil)))
                          :step (gethash "name" step))
                    actual)))
        (error (push (list :error (error-message-string err)) actual)))
      (setq actual (nreverse actual))
      (let ((expected (gethash "expected" case)))
        (unless (= (length actual) (length expected))
          (error "Jamba modify case %s: result count expected %d got %d"
                 (gethash "label" case) (length expected) (length actual)))
        (cl-loop for got in actual for want in expected for step in steps do
                 (let ((error-value (gethash "error" want)))
                   (if error-value
                       (unless (equal got (list :error error-value))
                         (error "Jamba modify case %s (%s): expected error %S, got %S"
                                (gethash "label" case) (gethash "name" step)
                                error-value got))
                     (let ((outputs (gethash "outputs" want))
                           (pending (gethash "pending" want)))
                       (unless (and (equal (plist-get got :step) (gethash "name" step))
                                    (equal (plist-get got :outputs) outputs)
                                    (equal (plist-get got :pending)
                                           (if (eq pending :null) :null pending)))
                         (error "Jamba modify case %s (%s): expected outputs/pending %S/%S, got %S/%S"
                                (gethash "label" case) (gethash "name" step)
                                outputs pending (plist-get got :outputs)
                                (plist-get got :pending))))))
                 (cl-incf count)))))
  (princ (format "Jamba modify parity: %d cases passed\n" count)))

;;; convert-jamba-modify-test.el ends here
